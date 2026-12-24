//! FreeSolv v0.52: 642 neutral molecules with experimental hydration free
//! energies, one 3D structure each.
//!
//! Topology and coordinates come from `sdffiles/<id>.sdf` (angstroms). 37
//! files write nitro and nitrate groups as a neutral nitrogen with two
//! single-bonded O-; [`fix_nitro`] rewrites them to the charge-separated
//! form (N+, one N=O, one O-). Every structure is checked against the
//! database SMILES by graph isomorphism.

use std::path::Path;

use kekule::molecule::BondOrder;
use rayon::prelude::*;
use serde_json::Value;

use super::chem::{self, Charger, ConnectionTable, Topology};
use super::graph::isomorphism;
use super::output::{
    to_nm, Conformer, ConformerSource, Molecule, Report, Skips, Targets, Writer, KJ_PER_KCAL,
};
use super::{sample_indices, Options, Skip};

/// The FreeSolv checkout, relative to the data directory.
const ROOT: &str = "raw/freesolv/repo";

/// The entries of `database.json` by id.
fn read_database(path: &Path) -> Result<serde_json::Map<String, Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("Cannot parse {}: {e}", path.display()))
}

/// Rewrites nitro and nitrate groups drawn as a neutral nitrogen with two
/// or more terminal, single-bonded O- into the charge-separated form: the
/// nitrogen becomes N+ and its first such oxygen becomes a neutral, double
/// bonded O. Returns the number of groups rewritten.
pub(crate) fn fix_nitro(table: &mut ConnectionTable) -> usize {
    let n = table.atom_count();
    let mut degree = vec![0usize; n];
    for &(a, b, _) in &table.bonds {
        degree[a] += 1;
        degree[b] += 1;
    }
    let mut fixed = 0;
    for nitrogen in 0..n {
        if table.elements[nitrogen] != 7 || table.formal_charges[nitrogen] != 0 {
            continue;
        }
        let oxides: Vec<usize> = table
            .bonds
            .iter()
            .enumerate()
            .filter_map(|(index, &(a, b, order))| {
                let other = if a == nitrogen {
                    b
                } else if b == nitrogen {
                    a
                } else {
                    return None;
                };
                (order == BondOrder::Single
                    && table.elements[other] == 8
                    && table.formal_charges[other] == -1
                    && degree[other] == 1)
                    .then_some(index)
            })
            .collect();
        if oxides.len() < 2 {
            continue;
        }
        let bond = oxides[0];
        let (a, b, _) = table.bonds[bond];
        let oxygen = if a == nitrogen { b } else { a };
        table.formal_charges[nitrogen] = 1;
        table.formal_charges[oxygen] = 0;
        table.bonds[bond].2 = BondOrder::Double;
        fixed += 1;
    }
    fixed
}

/// Writes pentavalent nitro groups `N(=O)=O` of a SMILES string in the
/// charge-separated form `[N+](=O)[O-]`, which kekule (like RDKit) accepts.
pub(crate) fn normalize_nitro_smiles(smiles: &str) -> String {
    smiles.replace("N(=O)=O", "[N+](=O)[O-]")
}

/// The record of one database entry and its number of rewritten nitro groups.
fn process(
    id: &str,
    entry: &Value,
    options: &Options,
    charger: &Charger,
) -> Result<(Molecule, usize), Skip> {
    let path = format!("{ROOT}/sdffiles/{id}.sdf");
    let text = std::fs::read_to_string(options.data_path(&path))
        .map_err(|e| Skip::new("sdf: read", format!("{path}: {e}")))?;
    let document = kekule::sdf::parse_str(&text, Default::default())
        .map_err(|e| Skip::new("sdf: parse", e.to_string()))?;
    let record = document
        .records()
        .first()
        .ok_or_else(|| Skip::new("sdf: parse", "The file has no record."))?;
    let mut table = ConnectionTable::from_molfile(record.molfile())?;
    let nitro_groups = fix_nitro(&mut table);
    if table.formal_charge() != 0 {
        return Err(Skip::new(
            "formal charge not zero",
            format!(
                "The SDF's formal charges sum to {} after the nitro fix.",
                table.formal_charge()
            ),
        ));
    }

    let mut notes = Vec::new();
    let database_smiles = entry["smiles"].as_str().unwrap_or("");
    let smiles = normalize_nitro_smiles(database_smiles);
    if smiles != database_smiles {
        notes.push(format!(
            "database SMILES {database_smiles:?} written with [N+](=O)[O-] for N(=O)=O"
        ));
    }
    let reference = Topology::of(&chem::molecule_from_smiles(&smiles)?)?;
    isomorphism(&reference.graph(), &table.graph()).map_err(|failure| {
        Skip::new(
            "sdf does not match the database SMILES",
            format!("{id}: {}.", failure.reason()),
        )
    })?;

    let (molecule, topology) = table.perceived()?;
    let (charges_ash, charges_ash_source) = charger.charges(&molecule)?;
    if nitro_groups > 0 {
        notes.push(format!(
            "{nitro_groups} nitro/nitrate group(s) rewritten from N(O-)(O-) to [N+](=O)[O-]"
        ));
    }
    let kj = |key: &str| entry[key].as_f64().map(|x| x * KJ_PER_KCAL);
    let molecule = Molecule {
        id: id.to_owned(),
        dataset: options.dataset.name(),
        smiles,
        name: entry["iupac"].as_str().map(str::to_owned),
        elements: topology.elements,
        formal_charges: topology.formal_charges,
        bonds: topology.bonds,
        charges_ash,
        charges_ash_source,
        conformers: vec![Conformer {
            coords: to_nm(&chem::raw_positions(record.molfile())),
            target: None,
            source: ConformerSource {
                path: Some(path),
                ..Default::default()
            },
        }],
        targets: Targets {
            dg_exp: kj("expt"),
            dg_exp_unc: kj("d_expt"),
        },
        notes,
    };
    molecule.validate()?;
    Ok((molecule, nitro_groups))
}

/// Prepares `freesolv`.
pub(crate) fn prepare(options: &Options) -> Result<Report, String> {
    let source = format!("{ROOT}/database.json");
    let database = read_database(&options.data_path(&source))?;
    let mut entries: Vec<(&String, &Value)> = database.iter().collect();
    entries.sort_by_key(|(id, _)| *id);
    let chosen = sample_indices(entries.len(), options.limit);
    let charger = Charger::rosemary()?;
    let results: Vec<_> = chosen
        .par_iter()
        .map(|&i| process(entries[i].0, entries[i].1, options, &charger))
        .collect();
    let mut writer = Writer::create(options, &charger, &source)?;
    let mut skips = Skips::default();
    let mut fixed_molecules = 0;
    let mut fixed_groups = 0;
    for (&i, result) in chosen.iter().zip(results) {
        match result {
            Ok((molecule, nitro_groups)) => {
                fixed_molecules += usize::from(nitro_groups > 0);
                fixed_groups += nitro_groups;
                writer.molecule(&molecule)?;
            }
            Err(skip) => skips.add_named(entries[i].0, &skip),
        }
    }
    writer.finish(
        chosen.len(),
        skips,
        Skips::default(),
        serde_json::json!({
            "database_molecules": entries.len(),
            "nitro_fix": {"molecules": fixed_molecules, "groups": fixed_groups},
        }),
    )
}
