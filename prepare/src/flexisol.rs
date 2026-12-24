//! FlexiSol: 297 neutral molecules with experimental water solvation free
//! energies and QM conformer ensembles (gas and solution geometries).
//!
//! The conformers are plain XYZ files in angstroms, without bonds. Topology
//! comes from the reference SMILES (kekule, hydrogens added); each XYZ is
//! interpreted by kekule (connectivity from covalent radii) and mapped onto
//! the SMILES molecule by element-labelled graph isomorphism, so the output
//! atom order is the SMILES order for every conformer.

use std::collections::HashMap;
use std::path::Path;

use kekule::molecule::Element;
use rayon::prelude::*;

use super::chem::{self, Charger, Topology};
use super::graph::{isomorphism, LabeledGraph};
use super::output::{
    to_nm, Conformer, ConformerSource, Molecule, Report, Skips, Targets, Writer, KJ_PER_KCAL,
    KJ_PER_MOL_PER_HARTREE,
};
use super::{sample_indices, Options, Skip};

/// The FlexiSol checkout, relative to the data directory.
const ROOT: &str = "raw/flexisol/repo";
const REFERENCES: &str = "data/references/dgsolv-references.csv";
const ENERGIES: &str = "data/raw_energies/energies.csv";
const PHASES: [&str; 2] = ["solv", "gas"];

/// Splits one CSV line into fields (RFC 4180 quoting, no embedded newlines).
pub(crate) fn csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => fields.push(std::mem::take(&mut field)),
            _ => field.push(c),
        }
    }
    fields.push(field);
    fields
}

/// A water reference entry.
#[derive(Debug, Clone)]
struct Entry {
    name: String,
    iupac: String,
    smiles: String,
    dg_kcal: f64,
}

fn read_references(path: &Path) -> Result<Vec<Entry>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header = csv_fields(lines.next().unwrap_or(""));
    let column = |name: &str| csv_column(&header, name, path);
    let (name, iupac, solvent, smiles, value) = (
        column("FlexiSol Name")?,
        column("IUPAC Name")?,
        column("Solvent")?,
        column("SMILES")?,
        header
            .iter()
            .position(|h| h.starts_with("Value"))
            .ok_or_else(|| format!("{} has no Value column.", path.display()))?,
    );
    let mut entries = Vec::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let fields = csv_fields(line);
        let get = |i: usize| fields.get(i).map_or("", |s| s.trim());
        if get(solvent) != "water" {
            continue;
        }
        let dg_kcal = get(value)
            .parse::<f64>()
            .map_err(|_| format!("{}: bad value in {line:?}.", path.display()))?;
        entries.push(Entry {
            name: get(name).to_owned(),
            iupac: get(iupac).to_owned(),
            smiles: get(smiles).to_owned(),
            dg_kcal,
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(entries)
}

/// The index of column `name` in the header of `path`.
pub(crate) fn csv_column(header: &[String], name: &str, path: &Path) -> Result<usize, String> {
    header
        .iter()
        .position(|h| h.trim() == name)
        .ok_or_else(|| format!("{} has no column {name:?}.", path.display()))
}

/// r2SCAN-3c electronic energies (hartree) of the water structures in
/// `data/raw_energies/energies.csv`, by structure path
/// (`flexisol/<phase>/water/<dir>`).
fn read_energies(path: &Path) -> Result<HashMap<String, f64>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header = csv_fields(lines.next().unwrap_or(""));
    let key = csv_column(&header, "path", path)?;
    let energy = csv_column(&header, "el_r2scan-3c", path)?;
    Ok(lines
        .map(csv_fields)
        .filter(|fields| fields.get(key).is_some_and(|k| k.contains("/water/")))
        .filter_map(|fields| {
            let energy = fields.get(energy)?.trim().parse().ok()?;
            Some((fields[key].trim().to_owned(), energy))
        })
        .collect())
}

/// Conformer directories `<name>_chrg0_t0_c<k>` of one phase, by name,
/// sorted by `k`.
fn list_conformers(dir: &Path) -> Result<HashMap<String, Vec<(u32, String)>>, String> {
    let mut by_name: HashMap<String, Vec<(u32, String)>> = HashMap::new();
    let entries =
        std::fs::read_dir(dir).map_err(|e| format!("Cannot list {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Cannot list {}: {e}", dir.display()))?;
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let Some((name, rest)) = file_name.rsplit_once("_chrg") else {
            continue;
        };
        let Some(k) = rest
            .rsplit_once("_c")
            .and_then(|(_, k)| k.parse::<u32>().ok())
        else {
            continue;
        };
        by_name
            .entry(name.to_owned())
            .or_default()
            .push((k, file_name));
    }
    for list in by_name.values_mut() {
        list.sort();
    }
    Ok(by_name)
}

/// An element token of an XYZ file: a symbol in any letter case or an
/// atomic number.
fn element_of(token: &str) -> Option<u8> {
    if let Ok(z) = token.parse::<u8>() {
        return Element::from_atomic_number(z).map(Element::atomic_number);
    }
    let mut symbol = String::with_capacity(token.len());
    for (i, c) in token.chars().enumerate() {
        if i == 0 {
            symbol.extend(c.to_uppercase());
        } else {
            symbol.extend(c.to_lowercase());
        }
    }
    Element::from_symbol(&symbol).map(Element::atomic_number)
}

/// The atoms of an XYZ file as kekule interprets them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct XyzStructure {
    /// Atomic numbers.
    pub(crate) labels: Vec<u32>,
    /// Distance-inferred bonds `(i, j)`.
    pub(crate) bonds: Vec<(usize, usize)>,
    /// Coordinates as written, angstrom.
    pub(crate) coords: Vec<[f64; 3]>,
}

impl XyzStructure {
    /// Element-labelled connectivity graph.
    pub(crate) fn graph(&self) -> LabeledGraph {
        LabeledGraph::new(self.labels.clone(), self.bonds.iter().copied())
    }
}

/// Reads an XYZ file with kekule, which infers bonds from the distances
/// (covalent radii + 0.45 angstrom).
pub(crate) fn read_xyz(text: &str) -> Result<XyzStructure, Skip> {
    let document = kekule::xyz::parse_str(text, Default::default())
        .map_err(|e| Skip::new("xyz: parse", e.to_string()))?;
    if document.frames().len() != 1 {
        return Err(Skip::new(
            "xyz: frames",
            format!("The file has {} frames.", document.frames().len()),
        ));
    }
    let interpretation = document
        .interpret(Default::default())
        .map_err(|e| Skip::new("xyz: interpret", e.to_string()))?;
    let frame = &document.frames()[0];
    let mut labels = Vec::with_capacity(frame.atoms().len());
    let mut coords = Vec::with_capacity(frame.atoms().len());
    for atom in frame.atoms() {
        let z = element_of(atom.element()).ok_or_else(|| {
            Skip::new(
                "xyz: element",
                format!("Unknown element {:?}.", atom.element()),
            )
        })?;
        labels.push(u32::from(z));
        let p = atom.position();
        coords.push([p.x, p.y, p.z]);
    }
    let bonds = interpretation
        .report()
        .inferred_bonds()
        .iter()
        .map(|bond| {
            let [a, b] = bond.atoms();
            (a.index(), b.index())
        })
        .collect();
    Ok(XyzStructure {
        labels,
        bonds,
        coords,
    })
}

/// The record of one entry, with the conformers it had to skip.
fn process(
    entry: &Entry,
    options: &Options,
    conformers: &[HashMap<String, Vec<(u32, String)>>; 2],
    energies: &HashMap<String, f64>,
    charger: &Charger,
) -> Result<(Molecule, Vec<Skip>), Skip> {
    let molecule = chem::molecule_from_smiles(&entry.smiles)?;
    let topology = Topology::of(&molecule)?;
    let (charges_ash, charges_ash_source) = charger.charges(&molecule)?;
    let pattern = topology.graph();
    let mut out = Vec::new();
    let mut skips = Vec::new();
    let mut notes = Vec::new();
    for (phase, by_name) in PHASES.into_iter().zip(conformers) {
        let list = by_name.get(&entry.name).map_or(&[][..], Vec::as_slice);
        let before = out.len();
        for (_, dir) in list {
            let key = format!("flexisol/{phase}/water/{dir}");
            let path = format!("{ROOT}/{key}/coord.xyz");
            let coords = std::fs::read_to_string(options.data_path(&path))
                .map_err(|e| Skip::new("xyz: read", format!("{path}: {e}")))
                .and_then(|text| read_xyz(&text))
                .and_then(|xyz| match isomorphism(&pattern, &xyz.graph()) {
                    Ok(mapping) => Ok(mapping.iter().map(|&t| xyz.coords[t]).collect::<Vec<_>>()),
                    Err(failure) => Err(Skip::new(
                        format!("xyz does not match the SMILES: {}", failure.reason()),
                        format!("{}: {key}.", entry.name),
                    )),
                });
            match coords {
                Ok(coords) => out.push(Conformer {
                    coords: to_nm(&coords),
                    target: None,
                    source: ConformerSource {
                        phase: Some(phase),
                        path: Some(path),
                        el_r2scan_3c: energies.get(&key).map(|e| e * KJ_PER_MOL_PER_HARTREE),
                        ..Default::default()
                    },
                }),
                Err(skip) => skips.push(skip),
            }
        }
        let kept = out.len() - before;
        if kept == 0 {
            return Err(Skip::new(
                format!("no usable {phase} conformer"),
                format!(
                    "{}: none of {} {phase} conformers maps onto the SMILES ({} atoms).",
                    entry.name,
                    list.len(),
                    pattern.len()
                ),
            ));
        }
        if kept < list.len() {
            notes.push(format!("{kept} of {} {phase} conformers kept", list.len()));
        }
    }
    let molecule = Molecule {
        id: format!("flexisol:{}", entry.name),
        dataset: options.dataset.name(),
        smiles: entry.smiles.clone(),
        name: Some(entry.iupac.clone()),
        elements: topology.elements,
        formal_charges: topology.formal_charges,
        bonds: topology.bonds,
        charges_ash,
        charges_ash_source,
        conformers: out,
        targets: Targets {
            dg_exp: Some(entry.dg_kcal * KJ_PER_KCAL),
            dg_exp_unc: None,
        },
        notes,
    };
    molecule.validate()?;
    Ok((molecule, skips))
}

/// Prepares `flexisol`.
pub(crate) fn prepare(options: &Options) -> Result<Report, String> {
    let source = format!("{ROOT}/{REFERENCES}");
    let entries = read_references(&options.data_path(&source))?;
    let chosen = sample_indices(entries.len(), options.limit);
    let root = options.data_path(ROOT);
    let energies = read_energies(&root.join(ENERGIES))?;
    let conformers = [
        list_conformers(&root.join("flexisol/solv/water"))?,
        list_conformers(&root.join("flexisol/gas/water"))?,
    ];
    let charger = Charger::rosemary()?;
    let results: Vec<_> = chosen
        .par_iter()
        .map(|&i| process(&entries[i], options, &conformers, &energies, &charger))
        .collect();
    let mut writer = Writer::create(options, &charger, &source)?;
    let mut skips = Skips::default();
    let mut conformer_skips = Skips::default();
    let mut mapped = [0; 2];
    for (&i, result) in chosen.iter().zip(results) {
        match result {
            Ok((molecule, skipped)) => {
                for skip in &skipped {
                    conformer_skips.add(skip);
                }
                for conformer in &molecule.conformers {
                    mapped[usize::from(conformer.source.phase == Some("gas"))] += 1;
                }
                writer.molecule(&molecule)?;
            }
            Err(skip) => skips.add_named(&entries[i].name, &skip),
        }
    }
    writer.finish(
        chosen.len(),
        skips,
        conformer_skips,
        serde_json::json!({
            "water_references": entries.len(),
            "conformers_mapped": {"solv": mapped[0], "gas": mapped[1]},
        }),
    )
}
