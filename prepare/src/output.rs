//! The prepared-record schema (`docs/DATA.md`, "Prepared records"), its
//! validation, the gzipped JSON Lines writer and the run report.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Serialize;

use super::chem::Charger;
use super::{Options, Skip};

/// Kilojoules per kilocalorie (thermochemical).
pub(crate) const KJ_PER_KCAL: f64 = 4.184;
/// Kilojoules per mole per hartree (CODATA 2018).
pub(crate) const KJ_PER_MOL_PER_HARTREE: f64 = 2_625.499_639_479_9;
/// Angstroms per nanometre (coordinates are divided by it, which keeps
/// short decimals short).
const ANGSTROM_PER_NM: f64 = 10.0;

/// Largest allowed |sum of charges - formal charge|, e.
const CHARGE_SUM_TOLERANCE: f64 = 1e-4;

/// Coordinates in angstrom converted to nm.
pub(crate) fn to_nm(coords: &[[f64; 3]]) -> Vec<[f64; 3]> {
    coords
        .iter()
        .map(|p| p.map(|x| x / ANGSTROM_PER_NM))
        .collect()
}

/// A bond: `[i, j, order, aromatic]`, `i < j`; order 1, 2, 3 = Kekule
/// single/double/triple, 4 = any other order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct BondRecord(
    pub(crate) usize,
    pub(crate) usize,
    pub(crate) u8,
    pub(crate) bool,
);

/// One prepared molecule.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Molecule {
    pub(crate) id: String,
    pub(crate) dataset: &'static str,
    pub(crate) smiles: String,
    pub(crate) name: Option<String>,
    pub(crate) elements: Vec<u8>,
    pub(crate) formal_charges: Vec<i8>,
    pub(crate) bonds: Vec<BondRecord>,
    pub(crate) charges_ash: Vec<f64>,
    pub(crate) charges_ash_source: &'static str,
    pub(crate) conformers: Vec<Conformer>,
    pub(crate) targets: Targets,
    pub(crate) notes: Vec<String>,
}

/// One geometry of a molecule.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Conformer {
    /// nm.
    pub(crate) coords: Vec<[f64; 3]>,
    pub(crate) target: Option<ConformerTarget>,
    pub(crate) source: ConformerSource,
}

/// Per-conformer fit target.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ConformerTarget {
    /// kJ/mol/nm.
    pub(crate) mean_force: Vec<[f64; 3]>,
}

/// Where a conformer comes from; absent fields are left out.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct ConformerSource {
    /// Riniker: 1-based record number in `dataset.sdf.gz`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) record: Option<u64>,
    /// FlexiSol: `solv` or `gas`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) phase: Option<&'static str>,
    /// Source file, relative to the data directory (`<file>#<key>` for a
    /// geometry stored inside a JSON file).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<String>,
    /// FlexiSol: r2SCAN-3c electronic energy, kJ/mol.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) el_r2scan_3c: Option<f64>,
}

/// Molecule-level targets, kJ/mol; `null` when the dataset has none.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct Targets {
    pub(crate) dg_exp: Option<f64>,
    pub(crate) dg_exp_unc: Option<f64>,
}

impl Molecule {
    /// Checks array lengths, finiteness, bonds and the charge sum.
    pub(crate) fn validate(&self) -> Result<(), Skip> {
        let n = self.elements.len();
        let fail = |what: &str| Err(Skip::new("validation", format!("{}: {what}.", self.id)));
        if n == 0 {
            return fail("no atoms");
        }
        if self.formal_charges.len() != n || self.charges_ash.len() != n {
            return fail("per-atom arrays differ in length");
        }
        let mut seen = std::collections::HashSet::new();
        for &BondRecord(a, b, order, _) in &self.bonds {
            if a >= b || b >= n || !(1..=4).contains(&order) || !seen.insert((a, b)) {
                return fail("invalid or repeated bond");
            }
        }
        let formal: f64 = self.formal_charges.iter().map(|&q| f64::from(q)).sum();
        check_charges(&self.charges_ash, formal).map_err(|detail| {
            Skip::new(
                "validation: Ash charge sum",
                format!("{}: Ash charges {detail}", self.id),
            )
        })?;
        if self.conformers.is_empty() {
            return fail("no conformers");
        }
        for (index, conformer) in self.conformers.iter().enumerate() {
            let forces = conformer.target.as_ref().map(|t| &t.mean_force);
            for (what, values) in [("coordinates", Some(&conformer.coords)), ("forces", forces)] {
                let Some(values) = values else { continue };
                if values.len() != n {
                    return fail(&format!(
                        "conformer {index} has {what} for {} of {n} atoms",
                        values.len()
                    ));
                }
                if values.iter().flatten().any(|v| !v.is_finite()) {
                    return fail(&format!("conformer {index} has non-finite {what}"));
                }
            }
        }
        if [self.targets.dg_exp, self.targets.dg_exp_unc]
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return fail("non-finite target");
        }
        Ok(())
    }
}

/// Checks that charges are finite and sum to `formal` within
/// [`CHARGE_SUM_TOLERANCE`].
pub(crate) fn check_charges(charges: &[f64], formal: f64) -> Result<(), String> {
    if charges.iter().any(|q| !q.is_finite()) {
        return Err("are not finite".into());
    }
    let sum: f64 = charges.iter().sum();
    if (sum - formal).abs() > CHARGE_SUM_TOLERANCE {
        return Err(format!(
            "sum to {sum:.6} e, not the formal charge {formal} e"
        ));
    }
    Ok(())
}

/// Gzipped JSON Lines writer: a header first, then one molecule per line.
/// It keeps the counts of the report.
pub(crate) struct Writer {
    encoder: GzEncoder<BufWriter<File>>,
    path: PathBuf,
    partial: PathBuf,
    dataset: &'static str,
    molecules: usize,
    conformers: usize,
    charge_sources: BTreeMap<&'static str, usize>,
}

impl Writer {
    /// Creates `<out>.part` and writes the header; [`Self::finish`] renames
    /// it. `source` is the dataset's main input file.
    pub(crate) fn create(
        options: &Options,
        charger: &Charger,
        source: &str,
    ) -> Result<Self, String> {
        let path = options.out.clone();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
        }
        let mut partial = path.as_os_str().to_owned();
        partial.push(".part");
        let partial = PathBuf::from(partial);
        let file = File::create(&partial)
            .map_err(|e| format!("Cannot create {}: {e}", partial.display()))?;
        let dataset = options.dataset.name();
        let mut writer = Self {
            encoder: GzEncoder::new(BufWriter::with_capacity(1 << 20, file), Compression::new(6)),
            path,
            partial,
            dataset,
            molecules: 0,
            conformers: 0,
            charge_sources: BTreeMap::new(),
        };
        writer.line(&serde_json::json!({
            "format": "alpb-ff/prepared",
            "version": 2,
            "dataset": dataset,
            "generator": concat!("alpbff-prepare ", env!("CARGO_PKG_VERSION")),
            "units": {"coords": "nm", "mean_force": "kJ/mol/nm", "charges": "e", "energies": "kJ/mol"},
            "charge_model": charger.model_file(),
            "source": source,
            "limit": options.limit,
        }))?;
        Ok(writer)
    }

    fn line<T: Serialize>(&mut self, value: &T) -> Result<(), String> {
        serde_json::to_writer(&mut self.encoder, value)
            .map_err(|e| format!("Cannot write {}: {e}", self.partial.display()))?;
        self.encoder
            .write_all(b"\n")
            .map_err(|e| format!("Cannot write {}: {e}", self.partial.display()))
    }

    /// Writes one molecule line.
    pub(crate) fn molecule(&mut self, molecule: &Molecule) -> Result<(), String> {
        self.line(molecule)?;
        self.molecules += 1;
        self.conformers += molecule.conformers.len();
        *self
            .charge_sources
            .entry(molecule.charges_ash_source)
            .or_default() += 1;
        Ok(())
    }

    /// Finishes the gzip stream, renames the file into place and returns the
    /// report.
    pub(crate) fn finish(
        self,
        molecules_considered: usize,
        molecules_skipped: Skips,
        conformers_skipped: Skips,
        details: serde_json::Value,
    ) -> Result<Report, String> {
        let partial = &self.partial;
        self.encoder
            .finish()
            .and_then(|buffered| buffered.into_inner().map_err(|e| e.into_error()))
            .and_then(|file| file.sync_all())
            .map_err(|e| format!("Cannot finish {}: {e}", partial.display()))?;
        std::fs::rename(partial, &self.path)
            .map_err(|e| format!("Cannot rename {} into place: {e}", partial.display()))?;
        Ok(Report {
            dataset: self.dataset,
            molecules_considered,
            molecules_written: self.molecules,
            conformers_written: self.conformers,
            molecules_skipped,
            conformers_skipped,
            charge_sources: self.charge_sources,
            details,
        })
    }
}

/// Counts of skipped items by reason, with a few example messages.
#[derive(Debug, Default, Serialize)]
pub(crate) struct Skips {
    pub(crate) counts: BTreeMap<String, usize>,
    pub(crate) examples: BTreeMap<String, Vec<String>>,
}

impl Skips {
    /// Records one skip.
    pub(crate) fn add(&mut self, skip: &Skip) {
        *self.counts.entry(skip.reason.clone()).or_default() += 1;
        let examples = self.examples.entry(skip.reason.clone()).or_default();
        if examples.len() < 5 {
            examples.push(skip.detail.clone());
        }
    }

    /// Records the skip of the molecule named `name`; the example message
    /// starts with the name unless it already contains it.
    pub(crate) fn add_named(&mut self, name: &str, skip: &Skip) {
        if skip.detail.contains(name) {
            self.add(skip);
        } else {
            self.add(&Skip::new(
                skip.reason.clone(),
                format!("{name}: {}", skip.detail),
            ));
        }
    }

    /// Total number of skips.
    pub(crate) fn total(&self) -> usize {
        self.counts.values().sum()
    }
}

/// The run report written next to the output (`<name>.report.json`).
#[derive(Debug, Serialize)]
pub(crate) struct Report {
    pub(crate) dataset: &'static str,
    pub(crate) molecules_considered: usize,
    pub(crate) molecules_written: usize,
    pub(crate) conformers_written: usize,
    pub(crate) molecules_skipped: Skips,
    pub(crate) conformers_skipped: Skips,
    pub(crate) charge_sources: BTreeMap<&'static str, usize>,
    pub(crate) details: serde_json::Value,
}

/// `<dir>/<stem>.report.json` for an output `<dir>/<stem>.jsonl.gz`.
pub(crate) fn report_path(output: &Path) -> PathBuf {
    let name = output
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = name
        .strip_suffix(".jsonl.gz")
        .or_else(|| name.strip_suffix(".gz"))
        .unwrap_or(&name);
    output.with_file_name(format!("{stem}.report.json"))
}

/// Writes the report as pretty JSON.
pub(crate) fn write_report(path: &Path, report: &Report) -> Result<(), String> {
    let text = serde_json::to_string_pretty(report)
        .map_err(|e| format!("Cannot serialise the report: {e}"))?;
    std::fs::write(path, text + "\n").map_err(|e| format!("Cannot write {}: {e}", path.display()))
}
