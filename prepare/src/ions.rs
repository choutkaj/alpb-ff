//! Aqueous ions: experimental hydration free energies of singly charged
//! organic ions from three sources, put on one proton scale.
//!
//! - IonSolv-Aq (Zheng & Green 2023): 273 ions (155 cations, 118 anions) with
//!   DFT geometries optimized in SMD water, in the gas phase (SMD gas) and for
//!   COSMO-RS. The SMD-water geometry is used, then SMD gas, then COSMO-RS.
//! - DISSOLVE (Nevolianis et al. 2023): 107 ions with a water value, one
//!   geometry each (`charged_molecules/i<Number>.xyz`). The CSV is latin-1.
//! - DISSOLVE2-ANIONS (Nevolianis, Zheng et al. 2025): 3776 anions in water,
//!   gas-phase geometries in `xyz_info.json`.
//!
//! Every value comes from the cycle ΔG_solv(ion) = f(pKa, ΔG_gas,
//! ΔG_solv(neutral), ΔG_solv(H⁺)), each source with its own ΔG_solv(H⁺). The
//! apparent proton value P of every record is recomputed from the cycle
//! inputs ([`Cycle::apparent_proton`]); the source mean P_d moves the values
//! onto IonSolv-Aq's scale (P_ref = −265.9 kcal/mol, 1 M standard state):
//! ΔG_ref = ΔG − z (P_d − P_ref) ([`to_reference`]).
//!
//! Topology comes from the ion SMILES (kekule, hydrogens appended after the
//! heavy atoms); the geometry is mapped onto it by element-labelled graph
//! isomorphism as for FlexiSol, so atoms are in the SMILES order.
//!
//! A graph (elements, formal charges, bonds, explicit hydrogens; no stereo)
//! that occurs in several sources is kept from one of them only, by priority
//! IonSolv-Aq > DISSOLVE > DISSOLVE2-ANIONS. Records of one source with the
//! same graph are all kept ([`deduplicate`]).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rayon::prelude::*;
use serde_json::{json, Value};

use super::chem::{self, Charger, Topology};
use super::flexisol::{csv_column, csv_fields, read_xyz, XyzStructure};
use super::graph::{isomorphism, LabeledGraph};
use super::output::{
    to_nm, Conformer, ConformerSource, Molecule, Report, Skips, Targets, Writer, KJ_PER_KCAL,
};
use super::{sample_indices, Options, Skip};

/// IonSolv-Aq table, relative to the data directory.
const IONSOLV_CSV: &str = "raw/ionsolv_aq/archive/ionsolv_v1a.csv";
/// IonSolv-Aq geometry sets, relative to the data directory.
const IONSOLV_XYZ: &str = "raw/ionsolv_aq/xyzs/xyzs/ionsolv_aq";
/// IonSolv-Aq geometry sets in order of preference.
const IONSOLV_SETS: [&str; 3] = ["smd_solvent", "smd_gas", "cosmors"];
/// DISSOLVE table (latin-1), relative to the data directory.
const DISSOLVE_CSV: &str = "raw/dissolve/bag/10.22000-883/data/dataset/DISSOLVE.csv";
/// DISSOLVE ion geometries, relative to the data directory.
const DISSOLVE_XYZ: &str = "raw/dissolve/xyz/xyz_files/charged_molecules";
/// Geometry set name of DISSOLVE conformers.
const DISSOLVE_SET: &str = "charged_molecules";
/// DISSOLVE2-ANIONS table, relative to the data directory.
const D2A_CSV: &str = "raw/anion2025/data/data/DISSOLVE2-ANIONS.csv";
/// DISSOLVE2-ANIONS geometries (JSON), relative to the data directory.
const D2A_XYZ: &str = "raw/anion2025/data/data/xyz_info.json";
/// Geometry set name of DISSOLVE2-ANIONS conformers (the JSON field).
const D2A_SET: &str = "xyz_ion";

/// ΔG_solv(H⁺) of IonSolv-Aq, the common scale, kcal/mol (1 M).
pub(crate) const PROTON_REF_KCAL: f64 = -265.9;
/// Gas constant, kcal/mol/K.
const GAS_CONSTANT_KCAL: f64 = 0.001_987_204_3;
/// Temperature of the data, K.
const TEMPERATURE_K: f64 = 298.15;
/// Gas (1 atm) to solution (1 M) volume ratio at 298.15 K.
const STANDARD_STATE_RATIO: f64 = 24.46;
/// Largest standard deviation of a source's apparent proton values,
/// kcal/mol; a larger spread stops the run.
const PROTON_SPREAD_LIMIT_KCAL: f64 = 0.1;
/// Largest distance of one record's apparent proton value from its source's
/// median, kcal/mol; records farther away are skipped. The sources round
/// energies to 0.1 kcal/mol, which alone moves P by up to about 0.2.
const PROTON_RECORD_TOLERANCE_KCAL: f64 = 0.25;
/// DISSOLVE aqueous uncertainty (the paper's estimate), kcal/mol.
pub(crate) const DISSOLVE_UNC_KCAL: f64 = 1.5;
/// DISSOLVE2-ANIONS uncertainty (our assumption), kcal/mol.
pub(crate) const D2A_UNC_KCAL: f64 = 3.0;
/// Elements kept: H C N O F P S Cl Br I.
const ELEMENTS: [u8; 10] = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53];

/// RT at [`TEMPERATURE_K`], kcal/mol.
fn rt_kcal() -> f64 {
    GAS_CONSTANT_KCAL * TEMPERATURE_K
}

/// RT ln 24.46, the 1 atm to 1 M standard-state correction, kcal/mol.
pub(crate) fn standard_state_kcal() -> f64 {
    rt_kcal() * STANDARD_STATE_RATIO.ln()
}

/// RT ln 10, kcal/mol per pKa unit.
pub(crate) fn rt_ln10_kcal() -> f64 {
    rt_kcal() * std::f64::consts::LN_10
}

/// The three sources, in priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Source {
    IonSolv,
    Dissolve,
    D2a,
}

impl Source {
    const ALL: [Source; 3] = [Source::IonSolv, Source::Dissolve, Source::D2a];

    /// Id prefix and report key.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Source::IonSolv => "ionsolv",
            Source::Dissolve => "dissolve",
            Source::D2a => "d2a",
        }
    }

    fn index(self) -> usize {
        self as usize
    }

    fn table(self) -> &'static str {
        match self {
            Source::IonSolv => IONSOLV_CSV,
            Source::Dissolve => DISSOLVE_CSV,
            Source::D2a => D2A_CSV,
        }
    }
}

/// The thermodynamic-cycle inputs of one record: pKa in water, the gas-phase
/// deprotonation free energy (HA → A⁻ + H⁺ or BH⁺ → B + H⁺, 1 atm), the
/// neutral's and the ion's solvation free energies (1 M), kcal/mol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Cycle {
    pub(crate) pka: f64,
    pub(crate) dg_gas: f64,
    pub(crate) dg_neutral: f64,
    pub(crate) dg_ion: f64,
}

impl Cycle {
    /// The ΔG_solv(H⁺) (kcal/mol, 1 M) that closes this cycle for an ion of
    /// charge `charge` (−1: HA → A⁻ + H⁺, +1: BH⁺ → B + H⁺).
    pub(crate) fn apparent_proton(&self, charge: i8) -> f64 {
        let acid = rt_ln10_kcal() * self.pka - self.dg_gas - standard_state_kcal();
        if charge < 0 {
            acid + self.dg_neutral - self.dg_ion
        } else {
            self.dg_ion - self.dg_neutral + acid
        }
    }
}

/// `dg_kcal`, derived with ΔG_solv(H⁺) = `proton_kcal`, on the common scale
/// ([`PROTON_REF_KCAL`]): ΔG − z (P_d − P_ref), kcal/mol.
pub(crate) fn to_reference(dg_kcal: f64, charge: i8, proton_kcal: f64) -> f64 {
    dg_kcal - f64::from(charge) * (proton_kcal - PROTON_REF_KCAL)
}

/// Mean and population standard deviation (`NaN` for no values).
fn mean_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, variance.sqrt())
}

/// The proton scale of one source, from the apparent proton values of its
/// records.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScaleFit {
    /// Median of all values, kcal/mol.
    pub(crate) median_kcal: f64,
    /// Mean P_d of the values kept, kcal/mol.
    pub(crate) proton_kcal: f64,
    /// Their population standard deviation, kcal/mol.
    pub(crate) sd_kcal: f64,
    /// Values kept.
    pub(crate) kept: usize,
    /// Indices of values farther than [`PROTON_RECORD_TOLERANCE_KCAL`] from
    /// the median.
    pub(crate) outliers: Vec<usize>,
    /// Largest |P − P_d| of the values kept, kcal/mol.
    pub(crate) max_deviation_kcal: f64,
    /// Values kept with |P − P_d| above [`PROTON_SPREAD_LIMIT_KCAL`].
    pub(crate) beyond_spread_limit: usize,
}

/// Fits the proton scale of a source; `None` when no value stays.
pub(crate) fn fit_scale(values: &[f64]) -> Option<ScaleFit> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let outliers: Vec<usize> = (0..n)
        .filter(|&i| (values[i] - median).abs() > PROTON_RECORD_TOLERANCE_KCAL)
        .collect();
    let kept: Vec<f64> = (0..n)
        .filter(|i| outliers.binary_search(i).is_err())
        .map(|i| values[i])
        .collect();
    if kept.is_empty() {
        return None;
    }
    let (mean, sd) = mean_sd(&kept);
    let deviations = kept.iter().map(|p| (p - mean).abs());
    Some(ScaleFit {
        median_kcal: median,
        proton_kcal: mean,
        sd_kcal: sd,
        kept: kept.len(),
        outliers,
        max_deviation_kcal: deviations.clone().fold(0.0, f64::max),
        beyond_spread_limit: deviations.filter(|&d| d > PROTON_SPREAD_LIMIT_KCAL).count(),
    })
}

/// One candidate geometry of a record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Candidate {
    /// Geometry set, for the report.
    pub(crate) set: &'static str,
    /// IonSolv-Aq conformer number `k` of `<id>_c<k>.xyz`.
    pub(crate) conformer: Option<u32>,
    /// Provenance, relative to the data directory (`<file>#<key>` for a
    /// geometry inside a JSON file).
    pub(crate) path: String,
    /// The XYZ text.
    pub(crate) xyz: String,
}

/// One ion record of a source.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub(crate) source: Source,
    pub(crate) key: String,
    pub(crate) name: Option<String>,
    pub(crate) smiles: String,
    /// Charge the source declares, ±1.
    pub(crate) charge: i8,
    pub(crate) cycle: Cycle,
    /// Uncertainty of the ion value, kcal/mol.
    pub(crate) unc_kcal: f64,
    /// Geometries in order of preference.
    pub(crate) geometries: Vec<Candidate>,
}

/// One row of a source table: an entry, or why the row was left out.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Row {
    pub(crate) source: Source,
    /// Output id, `<source>:<key>`.
    pub(crate) id: String,
    pub(crate) result: Result<Entry, Skip>,
}

/// The rows of one source table.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceRows {
    pub(crate) source: Source,
    /// Data lines of the table.
    pub(crate) lines: usize,
    /// Lines that are not aqueous ion records (DISSOLVE rows without a water
    /// value, DISSOLVE2-ANIONS rows of other solvents).
    pub(crate) not_water: usize,
    pub(crate) rows: Vec<Row>,
}

/// Bytes read as latin-1 (ISO 8859-1): every byte is the code point of the
/// same value.
pub(crate) fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| char::from(b)).collect()
}

/// The fields of one CSV line with the header for column names.
struct Fields<'a> {
    header: &'a [String],
    fields: Vec<String>,
}

impl Fields<'_> {
    fn text(&self, i: usize) -> &str {
        self.fields.get(i).map_or("", |s| s.trim())
    }

    fn column(&self, i: usize) -> &str {
        self.header.get(i).map_or("?", |s| s.trim())
    }

    fn required(&self, i: usize) -> Result<&str, Skip> {
        match self.text(i) {
            "" => Err(Skip::new(
                "missing values",
                format!("Column {:?} is empty.", self.column(i)),
            )),
            value => Ok(value),
        }
    }

    fn number(&self, i: usize) -> Result<f64, Skip> {
        let value = self.required(i)?;
        value
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| {
                Skip::new(
                    "invalid value",
                    format!("Column {:?} holds {value:?}, not a number.", self.column(i)),
                )
            })
    }
}

/// The header fields and data lines of a CSV text (a BOM and blank lines are
/// dropped).
fn split_table(text: &str) -> (Vec<String>, Vec<&str>) {
    let mut lines = text.trim_start_matches('\u{feff}').lines();
    let header = csv_fields(lines.next().unwrap_or(""));
    (header, lines.filter(|l| !l.trim().is_empty()).collect())
}

fn row(source: Source, key: String, result: Result<Entry, Skip>) -> Row {
    Row {
        source,
        id: format!("{}:{key}", source.name()),
        result,
    }
}

/// Reads the IonSolv-Aq table; `geometries` maps ids to their candidates.
pub(crate) fn read_ionsolv(
    text: &str,
    geometries: &HashMap<String, Vec<Candidate>>,
) -> Result<SourceRows, String> {
    let (header, lines) = split_table(text);
    let col = |name: &str| csv_column(&header, name, Path::new(IONSOLV_CSV));
    let (id, smiles, dg, dg_error, gas, neutral, pka, charge, group) = (
        col("id")?,
        col("smiles")?,
        col("dGsolv")?,
        col("dGsolv_error")?,
        col("gas_acidity")?,
        col("dG_neutral")?,
        col("pKa")?,
        col("charge")?,
        col("ion_functional_group")?,
    );
    let entry = |f: &Fields<'_>, key: &str| -> Result<Entry, Skip> {
        let charge = match f.required(charge)? {
            "cation" => 1,
            "anion" => -1,
            other => {
                return Err(Skip::new(
                    "invalid value",
                    format!("Column \"charge\" holds {other:?}, not cation or anion."),
                ))
            }
        };
        Ok(Entry {
            source: Source::IonSolv,
            key: key.to_owned(),
            name: Some(f.text(group).to_owned()).filter(|s| !s.is_empty()),
            smiles: f.required(smiles)?.to_owned(),
            charge,
            cycle: Cycle {
                pka: f.number(pka)?,
                dg_gas: f.number(gas)?,
                dg_neutral: f.number(neutral)?,
                dg_ion: f.number(dg)?,
            },
            unc_kcal: f.number(dg_error)?,
            geometries: geometries.get(key).cloned().unwrap_or_default(),
        })
    };
    let rows = lines
        .iter()
        .map(|line| {
            let f = Fields {
                header: &header,
                fields: csv_fields(line),
            };
            let key = f.text(id).to_owned();
            let result = entry(&f, &key);
            row(Source::IonSolv, key, result)
        })
        .collect();
    Ok(SourceRows {
        source: Source::IonSolv,
        lines: lines.len(),
        not_water: 0,
        rows,
    })
}

/// DISSOLVE columns read, by position (the header repeats solvent names).
const DISSOLVE_COLUMNS: [(usize, &str); 8] = [
    (0, "Number"),
    (1, "IUPAC-Name"),
    (2, "Charge"),
    (5, "SMILES Ion"),
    (6, "Water"),
    (14, "dG_gas"),
    (15, "Water_neutral"),
    (20, "Water_pka"),
];

/// Reads the DISSOLVE table (already decoded from latin-1); `geometries`
/// maps numbers to their candidates. Rows without a water value are counted,
/// not read.
pub(crate) fn read_dissolve(
    text: &str,
    geometries: &HashMap<String, Vec<Candidate>>,
) -> Result<SourceRows, String> {
    let (header, lines) = split_table(text);
    for (index, name) in DISSOLVE_COLUMNS {
        if header.get(index).map(|h| h.trim()) != Some(name) {
            return Err(format!(
                "{DISSOLVE_CSV} column {index} is {:?}, not {name:?}.",
                header.get(index).map_or("", |h| h.trim())
            ));
        }
    }
    let [number, iupac, charge, smiles, water, gas, neutral, pka] = DISSOLVE_COLUMNS.map(|c| c.0);
    let entry = |f: &Fields<'_>, key: &str| -> Result<Entry, Skip> {
        let text = f.required(charge)?;
        let charge = match text.parse::<i8>() {
            Ok(z @ (-1 | 1)) => z,
            Ok(z) => {
                return Err(Skip::new(
                    "charge not +1 or -1",
                    format!("The source gives charge {z}."),
                ))
            }
            Err(_) => {
                return Err(Skip::new(
                    "invalid value",
                    format!("Column \"Charge\" holds {text:?}, not an integer."),
                ))
            }
        };
        Ok(Entry {
            source: Source::Dissolve,
            key: key.to_owned(),
            name: Some(f.text(iupac).to_owned()).filter(|s| !s.is_empty()),
            smiles: f.required(smiles)?.to_owned(),
            charge,
            cycle: Cycle {
                pka: f.number(pka)?,
                dg_gas: f.number(gas)?,
                dg_neutral: f.number(neutral)?,
                dg_ion: f.number(water)?,
            },
            unc_kcal: DISSOLVE_UNC_KCAL,
            geometries: geometries.get(key).cloned().unwrap_or_default(),
        })
    };
    let mut rows = Vec::new();
    let mut not_water = 0;
    for line in &lines {
        let f = Fields {
            header: &header,
            fields: csv_fields(line),
        };
        if f.text(water).is_empty() {
            not_water += 1;
            continue;
        }
        let key = f.text(number).to_owned();
        let result = entry(&f, &key);
        rows.push(row(Source::Dissolve, key, result));
    }
    Ok(SourceRows {
        source: Source::Dissolve,
        lines: lines.len(),
        not_water,
        rows,
    })
}

/// Reads the water rows of the DISSOLVE2-ANIONS table; `xyz_info` is the
/// parsed `xyz_info.json`, keyed by `key`.
pub(crate) fn read_d2a(text: &str, xyz_info: &Value) -> Result<SourceRows, String> {
    let (header, lines) = split_table(text);
    let col = |name: &str| csv_column(&header, name, Path::new(D2A_CSV));
    let (key_column, anion, solvent, dg, neutral, pka, gas) = (
        col("key")?,
        col("anion_smiles")?,
        col("solvent_smiles")?,
        col("dG_solv_ion")?,
        col("dG_solv_neutral")?,
        col("pKa")?,
        col("dG_gas")?,
    );
    let entry = |f: &Fields<'_>, key: &str| -> Result<Entry, Skip> {
        let smiles = f.required(anion)?.to_owned();
        let geometries = xyz_info
            .get(key)
            .and_then(|v| v.get(D2A_SET))
            .and_then(Value::as_str)
            .map(|text| Candidate {
                set: D2A_SET,
                conformer: None,
                path: format!("{D2A_XYZ}#{key}"),
                xyz: text.to_owned(),
            })
            .into_iter()
            .collect();
        Ok(Entry {
            source: Source::D2a,
            key: key.to_owned(),
            name: Some(smiles.clone()),
            smiles,
            charge: -1,
            cycle: Cycle {
                pka: f.number(pka)?,
                dg_gas: f.number(gas)?,
                dg_neutral: f.number(neutral)?,
                dg_ion: f.number(dg)?,
            },
            unc_kcal: D2A_UNC_KCAL,
            geometries,
        })
    };
    let mut rows = Vec::new();
    let mut not_water = 0;
    for line in &lines {
        let f = Fields {
            header: &header,
            fields: csv_fields(line),
        };
        if f.text(solvent) != "O" {
            not_water += 1;
            continue;
        }
        let key = f.text(key_column).to_owned();
        let result = entry(&f, &key);
        rows.push(row(Source::D2a, key, result));
    }
    Ok(SourceRows {
        source: Source::D2a,
        lines: lines.len(),
        not_water,
        rows,
    })
}

/// Names and texts of the `.xyz` files of `dir` (relative to `data`), the
/// names without the suffix, sorted.
fn xyz_files(data: &Path, dir: &str) -> Result<Vec<(String, String)>, String> {
    let list = |e: std::io::Error| format!("Cannot list {dir}: {e}");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(data.join(dir)).map_err(list)? {
        let name = entry.map_err(list)?.file_name();
        if let Some(stem) = name.to_string_lossy().strip_suffix(".xyz") {
            files.push((
                stem.to_owned(),
                read_text(data, &format!("{dir}/{stem}.xyz"))?,
            ));
        }
    }
    files.sort();
    Ok(files)
}

/// IonSolv-Aq candidates by id: every `<id>_c<k>.xyz` of [`IONSOLV_SETS`],
/// set by set, `k` ascending.
fn ionsolv_geometries(data: &Path) -> Result<HashMap<String, Vec<Candidate>>, String> {
    let mut by_id: HashMap<String, Vec<Candidate>> = HashMap::new();
    for set in IONSOLV_SETS {
        let dir = format!("{IONSOLV_XYZ}/{set}");
        let mut files: Vec<(u32, String, String, String)> = xyz_files(data, &dir)?
            .into_iter()
            .filter_map(|(stem, xyz)| {
                let (id, k) = stem.rsplit_once("_c")?;
                Some((k.parse().ok()?, id.to_owned(), stem, xyz))
            })
            .collect();
        files.sort();
        for (k, id, stem, xyz) in files {
            by_id.entry(id).or_default().push(Candidate {
                set,
                conformer: Some(k),
                path: format!("{dir}/{stem}.xyz"),
                xyz,
            });
        }
    }
    Ok(by_id)
}

/// DISSOLVE candidates by number, from `i<Number>.xyz`.
fn dissolve_geometries(data: &Path) -> Result<HashMap<String, Vec<Candidate>>, String> {
    Ok(xyz_files(data, DISSOLVE_XYZ)?
        .into_iter()
        .filter_map(|(stem, xyz)| {
            let candidate = Candidate {
                set: DISSOLVE_SET,
                conformer: None,
                path: format!("{DISSOLVE_XYZ}/{stem}.xyz"),
                xyz,
            };
            Some((stem.strip_prefix('i')?.to_owned(), vec![candidate]))
        })
        .collect())
}

/// Parses an ion SMILES after checking it is one fragment of the elements
/// kept, with all hydrogens explicit.
pub(crate) fn ion_molecule(smiles: &str) -> Result<kekule::molecule::Molecule, Skip> {
    let components = kekule::smiles::to_molecules(smiles)
        .map_err(|e| Skip::new("smiles: parse", e.to_string()))?;
    if components.len() != 1 {
        return Err(Skip::new(
            "multiple fragments",
            format!("The SMILES {smiles:?} has {} fragments.", components.len()),
        ));
    }
    for (_, atom) in components[0].atoms() {
        let element = atom.element();
        if !ELEMENTS.contains(&element.atomic_number()) {
            return Err(Skip::new(
                "element outside H C N O F P S Cl Br I",
                format!("The SMILES {smiles:?} contains {}.", element.symbol()),
            ));
        }
    }
    chem::molecule_from_smiles(smiles)
}

/// Largest number of shared-proton assignments tried per geometry.
const SHARED_PROTON_VARIANTS: usize = 16;

/// Bond lists of `structure` in which every hydrogen bonded to two or more
/// atoms (a proton shared by a strong hydrogen bond, within kekule's firm
/// bonding distance of both partners) keeps one of those bonds, shortest
/// first. Empty when no hydrogen is shared; at most
/// [`SHARED_PROTON_VARIANTS`] lists.
pub(crate) fn shared_proton_variants(structure: &XyzStructure) -> Vec<Vec<(usize, usize)>> {
    let n = structure.labels.len();
    let mut bonds_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (index, &(a, b)) in structure.bonds.iter().enumerate() {
        if a < n && b < n {
            bonds_of[a].push(index);
            bonds_of[b].push(index);
        }
    }
    let length = |index: usize| {
        let (a, b) = structure.bonds[index];
        let (p, q) = (structure.coords[a], structure.coords[b]);
        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
    };
    let shared: Vec<Vec<usize>> = (0..n)
        .filter(|&atom| structure.labels[atom] == 1 && bonds_of[atom].len() > 1)
        .map(|atom| {
            let mut bonds = bonds_of[atom].clone();
            bonds.sort_by(|&x, &y| length(x).total_cmp(&length(y)));
            bonds
        })
        .collect();
    if shared.is_empty() {
        return Vec::new();
    }
    let mut choices: Vec<Vec<usize>> = vec![Vec::new()];
    for options in &shared {
        let mut next = Vec::new();
        for prefix in &choices {
            for &bond in options {
                if next.len() < SHARED_PROTON_VARIANTS {
                    let mut choice = prefix.clone();
                    choice.push(bond);
                    next.push(choice);
                }
            }
        }
        choices = next;
    }
    choices
        .into_iter()
        .map(|chosen| {
            structure
                .bonds
                .iter()
                .enumerate()
                .filter(|(index, _)| {
                    chosen.contains(index) || !shared.iter().flatten().any(|b| b == index)
                })
                .map(|(_, &bond)| bond)
                .collect()
        })
        .collect()
}

/// A candidate geometry mapped onto a topology.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mapped {
    /// Index of the candidate.
    pub(crate) index: usize,
    /// Coordinates in the topology's atom order, angstrom.
    pub(crate) coords: Vec<[f64; 3]>,
    /// Why the candidates before it did not map.
    pub(crate) failures: Vec<Skip>,
    /// Whether a shared proton was assigned to the atom the SMILES gives.
    pub(crate) shared_proton: bool,
}

/// Maps one XYZ text onto `pattern`; on a mismatch, tries
/// [`shared_proton_variants`].
fn map_xyz(pattern: &LabeledGraph, text: &str, path: &str) -> Result<(Vec<[f64; 3]>, bool), Skip> {
    let structure = read_xyz(text)?;
    let (mapping, shared) = match isomorphism(pattern, &structure.graph()) {
        Ok(mapping) => (mapping, false),
        Err(failure) => shared_proton_variants(&structure)
            .into_iter()
            .find_map(|bonds| {
                let variant = LabeledGraph::new(structure.labels.clone(), bonds);
                isomorphism(pattern, &variant).ok()
            })
            .map(|mapping| (mapping, true))
            .ok_or_else(|| {
                Skip::new(
                    format!("xyz does not match the SMILES: {}", failure.reason()),
                    format!("{path} ({} atoms).", structure.labels.len()),
                )
            })?,
    };
    Ok((
        mapping.iter().map(|&t| structure.coords[t]).collect(),
        shared,
    ))
}

/// The first candidate geometry that maps onto `topology`, in order.
pub(crate) fn map_geometry(topology: &Topology, candidates: &[Candidate]) -> Result<Mapped, Skip> {
    if candidates.is_empty() {
        return Err(Skip::new(
            "missing geometry",
            "The source has no geometry for this ion.",
        ));
    }
    let pattern = topology.graph();
    let mut failures = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        match map_xyz(&pattern, &candidate.xyz, &candidate.path) {
            Ok((coords, shared_proton)) => {
                return Ok(Mapped {
                    index,
                    coords,
                    failures,
                    shared_proton,
                })
            }
            Err(skip) => failures.push(skip),
        }
    }
    let first = failures[0].reason.clone();
    let detail = failures
        .iter()
        .map(|s| format!("{} ({})", s.detail.trim_end_matches('.'), s.reason))
        .collect::<Vec<_>>()
        .join("; ");
    Err(Skip::new(
        first,
        format!(
            "None of {} geometries maps onto the SMILES ({} atoms): {detail}.",
            candidates.len(),
            pattern.len()
        ),
    ))
}

/// The graph that identifies a molecule for de-duplication: atoms labelled
/// by element and formal charge, bonds without orders, hydrogens explicit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Identity {
    graph: LabeledGraph,
    /// Sorted labels and bond count, compared before the isomorphism search.
    key: (Vec<u32>, usize),
}

impl Identity {
    pub(crate) fn of(topology: &Topology) -> Self {
        let labels: Vec<u32> = topology
            .elements
            .iter()
            .zip(&topology.formal_charges)
            .map(|(&z, &q)| (u32::from(z) << 8) | u32::from(q.cast_unsigned()))
            .collect();
        let mut sorted = labels.clone();
        sorted.sort_unstable();
        let graph = LabeledGraph::new(labels, topology.bonds.iter().map(|b| (b.0, b.1)));
        let key = (sorted, graph.edge_count());
        Self { graph, key }
    }

    /// Whether both graphs are the same molecule.
    pub(crate) fn same(&self, other: &Self) -> bool {
        self.key == other.key && isomorphism(&self.graph, &other.graph).is_ok()
    }
}

/// A record ready to be written.
#[derive(Debug, Clone)]
pub(crate) struct Processed {
    /// Position of the row over all sources (priority order).
    pub(crate) row: usize,
    pub(crate) source: Source,
    pub(crate) molecule: Molecule,
    pub(crate) identity: Identity,
    /// Geometry set of the conformer.
    pub(crate) geometry: &'static str,
    /// Whether the conformer is not the first candidate.
    pub(crate) fallback: bool,
    /// Whether a shared proton was assigned as in the SMILES.
    pub(crate) shared_proton: bool,
}

/// Builds the record of one entry; `proton_kcal` is its source's P_d.
pub(crate) fn process(
    row: usize,
    entry: &Entry,
    proton_kcal: f64,
    charger: &Charger,
) -> Result<Processed, Skip> {
    let molecule = ion_molecule(&entry.smiles)?;
    let topology = Topology::of(&molecule)?;
    let net: i64 = topology.formal_charges.iter().map(|&q| i64::from(q)).sum();
    if net.abs() != 1 {
        return Err(Skip::new(
            "charge not +1 or -1",
            format!("The SMILES {:?} has net charge {net}.", entry.smiles),
        ));
    }
    if net != i64::from(entry.charge) {
        return Err(Skip::new(
            "charge does not match the source",
            format!(
                "The SMILES {:?} has net charge {net}; the source gives {}.",
                entry.smiles, entry.charge
            ),
        ));
    }
    let mapped = map_geometry(&topology, &entry.geometries)?;
    let (charges_ash, charges_ash_source) = charger.charges(&molecule)?;
    let index = mapped.index;
    let candidate = &entry.geometries[index];
    let mut notes = Vec::new();
    if index > 0 {
        notes.push(format!(
            "geometry {}{}: {index} preferred geometr{} did not map onto the SMILES ({})",
            candidate.set,
            candidate
                .conformer
                .map_or(String::new(), |k| format!(" conformer {k}")),
            if index == 1 { "y" } else { "ies" },
            mapped.failures[0].reason
        ));
    }
    if mapped.shared_proton {
        notes.push(
            "a hydrogen within bonding distance of two atoms in the geometry (shared proton) is assigned as in the SMILES"
                .to_owned(),
        );
    }
    let id = format!("{}:{}", entry.source.name(), entry.key);
    let reference = to_reference(entry.cycle.dg_ion, entry.charge, proton_kcal);
    let identity = Identity::of(&topology);
    let molecule = Molecule {
        id,
        dataset: "ions",
        smiles: entry.smiles.clone(),
        name: entry.name.clone(),
        elements: topology.elements,
        formal_charges: topology.formal_charges,
        bonds: topology.bonds,
        charges_ash,
        charges_ash_source,
        conformers: vec![Conformer {
            coords: to_nm(&mapped.coords),
            target: None,
            source: ConformerSource {
                path: Some(candidate.path.clone()),
                ..Default::default()
            },
        }],
        targets: Targets {
            dg_exp: Some(reference * KJ_PER_KCAL),
            dg_exp_unc: Some(entry.unc_kcal * KJ_PER_KCAL),
        },
        notes,
    };
    molecule.validate()?;
    Ok(Processed {
        row,
        source: entry.source,
        molecule,
        identity,
        geometry: candidate.set,
        fallback: index > 0,
        shared_proton: mapped.shared_proton,
    })
}

/// A record dropped as the duplicate of an earlier one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dropped {
    pub(crate) source: Source,
    pub(crate) id: String,
    pub(crate) kept: String,
    /// `dg_exp` of the dropped record, kJ/mol.
    pub(crate) dg: f64,
    /// `dg_exp` of the kept record, kJ/mol.
    pub(crate) kept_dg: f64,
}

/// The result of de-duplication.
#[derive(Debug, Clone)]
pub(crate) struct Deduplicated {
    /// The records kept, in priority order.
    pub(crate) kept: Vec<Processed>,
    pub(crate) dropped: Vec<Dropped>,
    /// `dg_exp` differences (later minus earlier record, kJ/mol) of every
    /// pair of records of one molecule graph from two sources, by
    /// `<earlier source>/<later source>`.
    pub(crate) differences: BTreeMap<String, Vec<f64>>,
    /// The same for pairs within one source, which are kept, by
    /// `<source>/<source>`.
    pub(crate) within_source: BTreeMap<String, Vec<f64>>,
}

/// Drops every record whose molecule graph already occurs in a
/// higher-priority source (in [`Source::ALL`] order), and collects the value
/// differences within each graph.
///
/// Records of one source with the same graph are not duplicates to this
/// function: all are kept, with a note. In the current data they are 79
/// groups of DISSOLVE2-ANIONS (163 records) whose SMILES differ only in
/// stereo marks. Most are diastereomers with different values, such as
/// hydrogen maleate and fumarate; in 5 groups one SMILES leaves the stereo
/// open.
pub(crate) fn deduplicate(mut records: Vec<Processed>) -> Deduplicated {
    records.sort_by_key(|p| (p.source, p.row));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut by_key: HashMap<(Vec<u32>, usize), Vec<usize>> = HashMap::new();
    for (i, record) in records.iter().enumerate() {
        let candidates = by_key.entry(record.identity.key.clone()).or_default();
        match candidates
            .iter()
            .copied()
            .find(|&g| records[groups[g][0]].identity.same(&record.identity))
        {
            Some(g) => groups[g].push(i),
            None => {
                candidates.push(groups.len());
                groups.push(vec![i]);
            }
        }
    }
    let dg = |i: usize| records[i].molecule.targets.dg_exp.unwrap_or(f64::NAN);
    let mut dropped = Vec::new();
    let mut is_dropped = vec![false; records.len()];
    let mut differences: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut within_source: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut notes: Vec<(usize, String)> = Vec::new();
    for group in groups.iter().filter(|g| g.len() > 1) {
        for (a, &i) in group.iter().enumerate() {
            for &j in &group[a + 1..] {
                let key = format!("{}/{}", records[i].source.name(), records[j].source.name());
                let target = if records[i].source == records[j].source {
                    &mut within_source
                } else {
                    &mut differences
                };
                target.entry(key).or_default().push(dg(j) - dg(i));
            }
        }
        let first = group[0];
        let source = records[first].source;
        let (same, later): (Vec<usize>, Vec<usize>) =
            group.iter().partition(|&&j| records[j].source == source);
        for &j in &same[1..] {
            notes.push((
                j,
                format!(
                    "same graph (stereo aside) as {}, kept as a separate record",
                    records[first].molecule.id
                ),
            ));
        }
        if later.is_empty() {
            continue;
        }
        let ids: Vec<&str> = later
            .iter()
            .map(|&j| records[j].molecule.id.as_str())
            .collect();
        notes.push((
            first,
            format!("same molecule as {} (dropped)", ids.join(", ")),
        ));
        for &j in &later {
            is_dropped[j] = true;
            dropped.push(Dropped {
                source: records[j].source,
                id: records[j].molecule.id.clone(),
                kept: records[first].molecule.id.clone(),
                dg: dg(j),
                kept_dg: dg(first),
            });
        }
    }
    for (i, note) in notes {
        records[i].molecule.notes.push(note);
    }
    let kept = records
        .into_iter()
        .zip(is_dropped)
        .filter_map(|(record, dropped)| (!dropped).then_some(record))
        .collect();
    Deduplicated {
        kept,
        dropped,
        differences,
        within_source,
    }
}

/// Statistics of kJ/mol differences, in the kcal/mol of the sources.
fn difference_stats(values: &[f64]) -> Value {
    let (mean, sd) = mean_sd(values);
    let max_abs = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    json!({
        "pairs": values.len(),
        "mean_kcal_per_mol": mean / KJ_PER_KCAL,
        "sd_kcal_per_mol": sd / KJ_PER_KCAL,
        "max_abs_kcal_per_mol": max_abs / KJ_PER_KCAL,
    })
}

/// Fits the proton scale of every source and turns outlier records into
/// skips. Fails when a source's spread reaches [`PROTON_SPREAD_LIMIT_KCAL`].
pub(crate) fn apply_scales(rows: &mut [Row]) -> Result<[Option<ScaleFit>; 3], String> {
    let mut fits: [Option<ScaleFit>; 3] = [None, None, None];
    for source in Source::ALL {
        let records: Vec<(usize, f64)> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.source == source)
            .filter_map(|(i, r)| {
                let entry = r.result.as_ref().ok()?;
                Some((i, entry.cycle.apparent_proton(entry.charge)))
            })
            .collect();
        if records.is_empty() {
            continue;
        }
        let values: Vec<f64> = records.iter().map(|r| r.1).collect();
        let fit = fit_scale(&values).ok_or_else(|| {
            format!(
                "No {} record is within {PROTON_RECORD_TOLERANCE_KCAL} kcal/mol of the median apparent proton value.",
                source.name()
            )
        })?;
        if fit.sd_kcal >= PROTON_SPREAD_LIMIT_KCAL {
            return Err(format!(
                "The {} cycles do not share one proton value: the apparent dG_solv(H+) has a standard deviation of {:.3} kcal/mol over {} records (limit {PROTON_SPREAD_LIMIT_KCAL} kcal/mol).",
                source.name(),
                fit.sd_kcal,
                fit.kept
            ));
        }
        for &o in &fit.outliers {
            let (i, p) = records[o];
            rows[i].result = Err(Skip::new(
                "proton scale: cycle off the source mean",
                format!(
                    "The cycle gives dG_solv(H+) = {p:.3} kcal/mol, {:+.3} from the {} median {:.3} (tolerance {PROTON_RECORD_TOLERANCE_KCAL}).",
                    p - fit.median_kcal,
                    source.name(),
                    fit.median_kcal
                ),
            ));
        }
        fits[source.index()] = Some(fit);
    }
    Ok(fits)
}

/// Report entry of one source's proton scale.
fn scale_report(fit: &ScaleFit, rows: &[Row], source: Source) -> Value {
    let by_charge = |charge: i8| {
        let values: Vec<f64> = rows
            .iter()
            .filter(|r| r.source == source)
            .filter_map(|r| r.result.as_ref().ok())
            .filter(|e| e.charge == charge)
            .map(|e| e.cycle.apparent_proton(e.charge))
            .collect();
        if values.is_empty() {
            return Value::Null;
        }
        let (mean, sd) = mean_sd(&values);
        json!({"records": values.len(), "p_kcal_per_mol": mean, "sd_kcal_per_mol": sd})
    };
    json!({
        "records": fit.kept,
        "p_kcal_per_mol": fit.proton_kcal,
        "sd_kcal_per_mol": fit.sd_kcal,
        "median_kcal_per_mol": fit.median_kcal,
        "max_abs_deviation_kcal_per_mol": fit.max_deviation_kcal,
        "records_beyond_spread_limit": fit.beyond_spread_limit,
        "outliers_skipped": fit.outliers.len(),
        "anions": by_charge(-1),
        "cations": by_charge(1),
    })
}

fn read_text(data: &Path, path: &str) -> Result<String, String> {
    std::fs::read_to_string(data.join(path)).map_err(|e| format!("Cannot read {path}: {e}"))
}

/// Per-source counts for the report.
#[derive(Debug, Default)]
struct SourceFacts {
    considered: usize,
    written: usize,
    anions: usize,
    cations: usize,
    /// By reason.
    skipped: BTreeMap<String, usize>,
    geometry: BTreeMap<&'static str, usize>,
    fallback: usize,
    shared_proton: usize,
}

/// Prepares `ions`.
pub(crate) fn prepare(options: &Options) -> Result<Report, String> {
    let data = &options.data;
    let ionsolv = read_ionsolv(&read_text(data, IONSOLV_CSV)?, &ionsolv_geometries(data)?)?;
    let dissolve_bytes = std::fs::read(data.join(DISSOLVE_CSV))
        .map_err(|e| format!("Cannot read {DISSOLVE_CSV}: {e}"))?;
    let dissolve = read_dissolve(&latin1(&dissolve_bytes), &dissolve_geometries(data)?)?;
    let xyz_info: Value = serde_json::from_str(&read_text(data, D2A_XYZ)?)
        .map_err(|e| format!("Cannot parse {D2A_XYZ}: {e}"))?;
    let d2a = read_d2a(&read_text(data, D2A_CSV)?, &xyz_info)?;
    let tables = [&ionsolv, &dissolve, &d2a].map(|t| (t.source, t.lines, t.not_water));
    let mut rows: Vec<Row> = [ionsolv, dissolve, d2a]
        .into_iter()
        .flat_map(|t| t.rows)
        .collect();
    let fits = apply_scales(&mut rows)?;
    let chosen = sample_indices(rows.len(), options.limit);
    let charger = Charger::rosemary()?;
    let results: Vec<(usize, Result<Processed, Skip>)> = chosen
        .par_iter()
        .map(|&i| {
            // `apply_scales` fits every source that has entries.
            let result = match &rows[i].result {
                Ok(entry) => match &fits[entry.source.index()] {
                    Some(fit) => process(i, entry, fit.proton_kcal, &charger),
                    None => Err(Skip::new(
                        "proton scale: not fitted",
                        "The source has no proton scale.",
                    )),
                },
                Err(skip) => Err(skip.clone()),
            };
            (i, result)
        })
        .collect();

    let mut facts: [SourceFacts; 3] = Default::default();
    let mut skips = Skips::default();
    let mut processed = Vec::new();
    for (i, result) in results {
        let row = &rows[i];
        facts[row.source.index()].considered += 1;
        match result {
            Ok(p) => processed.push(p),
            Err(skip) => {
                skips.add_named(&row.id, &skip);
                *facts[row.source.index()]
                    .skipped
                    .entry(skip.reason)
                    .or_default() += 1;
            }
        }
    }
    let deduplicated = deduplicate(processed);
    for dropped in &deduplicated.dropped {
        let skip = Skip::new(
            "duplicate of a higher-priority record",
            format!("{} is the same molecule as {}.", dropped.id, dropped.kept),
        );
        skips.add(&skip);
        let f = &mut facts[dropped.source.index()];
        *f.skipped.entry(skip.reason).or_default() += 1;
    }
    let source = format!("{IONSOLV_CSV}; {DISSOLVE_CSV}; {D2A_CSV}");
    let mut writer = Writer::create(options, &charger, &source)?;
    for record in &deduplicated.kept {
        let f = &mut facts[record.source.index()];
        f.written += 1;
        if record
            .molecule
            .formal_charges
            .iter()
            .map(|&q| i64::from(q))
            .sum::<i64>()
            < 0
        {
            f.anions += 1;
        } else {
            f.cations += 1;
        }
        *f.geometry.entry(record.geometry).or_default() += 1;
        if record.fallback {
            f.fallback += 1;
        }
        if record.shared_proton {
            f.shared_proton += 1;
        }
        writer.molecule(&record.molecule)?;
    }
    let mut sources = serde_json::Map::new();
    let mut scales = serde_json::Map::new();
    for ((source, lines, not_water), f) in tables.into_iter().zip(&facts) {
        sources.insert(
            source.name().to_owned(),
            json!({
                "table": source.table(),
                "lines": lines,
                "not_aqueous_ion_rows": not_water,
                "considered": f.considered,
                "written": f.written,
                "written_anions": f.anions,
                "written_cations": f.cations,
                "skipped": f.skipped,
                "geometry_sets": f.geometry,
                "geometry_not_first_candidate": f.fallback,
                "shared_proton_assigned": f.shared_proton,
            }),
        );
        if let Some(fit) = &fits[source.index()] {
            scales.insert(source.name().to_owned(), scale_report(fit, &rows, source));
        }
    }
    let written_anions: usize = facts.iter().map(|f| f.anions).sum();
    let written_cations: usize = facts.iter().map(|f| f.cations).sum();
    let stats = |pairs: &BTreeMap<String, Vec<f64>>| -> serde_json::Map<String, Value> {
        pairs
            .iter()
            .map(|(key, values)| (key.clone(), difference_stats(values)))
            .collect()
    };
    let dropped: Vec<Value> = deduplicated
        .dropped
        .iter()
        .map(|d| {
            json!({
                "dropped": d.id,
                "kept": d.kept,
                "dropped_dg_exp_kj_per_mol": d.dg,
                "kept_dg_exp_kj_per_mol": d.kept_dg,
            })
        })
        .collect();
    writer.finish(
        chosen.len(),
        skips,
        Skips::default(),
        json!({
            "sources": sources,
            "written_anions": written_anions,
            "written_cations": written_cations,
            "proton_scale": {"p_ref_kcal_per_mol": PROTON_REF_KCAL, "sources": scales},
            "duplicates": {
                "policy": "A record is dropped when a higher-priority source (ionsolv > dissolve > d2a) has the same graph: elements, formal charges and bonds, without bond orders and stereo. Records of one source with the same graph are all kept.",
                "dropped": dropped,
                "pairs": stats(&deduplicated.differences),
                "same_graph_within_source_kept": stats(&deduplicated.within_source),
            },
        }),
    )
}
