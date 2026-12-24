//! Neutral solutes with experimental hydration free energies from SolProp
//! v1.2 (CombiSolv-Exp), one generated geometry each.
//!
//! `tools/data/solprop.py` writes the input: `solprop/solutes.csv`
//! (`id,smiles,dg_exp,dg_exp_unc`, kJ/mol, the last field empty where the
//! source has no spread) and `solprop/geometries/<id>.xyz`. Topology comes
//! from the SMILES, as for FlexiSol.

use rayon::prelude::*;

use super::chem::{self, Charger, Topology};
use super::flexisol::csv_fields;
use super::ions::{map_geometry, Candidate};
use super::output::{to_nm, Conformer, ConformerSource, Molecule, Report, Skips, Targets, Writer};
use super::{sample_indices, Options, Skip};

const TABLE: &str = "solprop/solutes.csv";
const GEOMETRIES: &str = "solprop/geometries";
const COLUMNS: &str = "id,smiles,dg_exp,dg_exp_unc";

/// A row of `solutes.csv`, kJ/mol.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Solute {
    pub(crate) id: String,
    pub(crate) smiles: String,
    pub(crate) dg_exp: f64,
    pub(crate) dg_exp_unc: Option<f64>,
}

/// Parses `solutes.csv`.
pub(crate) fn read_solutes(text: &str) -> Result<Vec<Solute>, String> {
    let mut lines = text.lines();
    let header = lines.next().unwrap_or("").trim();
    if header != COLUMNS {
        return Err(format!(
            "The solute table has the columns {header:?}; expected {COLUMNS:?}."
        ));
    }
    let mut solutes = Vec::new();
    for line in lines.filter(|l| !l.trim().is_empty()) {
        let fields = csv_fields(line);
        let [id, smiles, dg_exp, dg_exp_unc] = fields.as_slice() else {
            return Err(format!("The solute row {line:?} does not have 4 fields."));
        };
        let number = |text: &str| {
            text.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("The solute row {line:?} has the bad number {text:?}."))
        };
        solutes.push(Solute {
            id: id.clone(),
            smiles: smiles.clone(),
            dg_exp: number(dg_exp)?,
            dg_exp_unc: match dg_exp_unc.trim() {
                "" => None,
                text => Some(number(text)?),
            },
        });
    }
    Ok(solutes)
}

fn process(solute: &Solute, options: &Options, charger: &Charger) -> Result<Molecule, Skip> {
    let molecule = chem::molecule_from_smiles(&solute.smiles)?;
    let topology = Topology::of(&molecule)?;
    let (charges_ash, charges_ash_source) = charger.charges(&molecule)?;
    let path = format!("{GEOMETRIES}/{}.xyz", solute.id);
    let xyz = std::fs::read_to_string(options.data_path(&path))
        .map_err(|e| Skip::new("xyz: read", format!("{path}: {e}")))?;
    let candidate = Candidate {
        set: "etkdg_mmff94s",
        conformer: None,
        path,
        xyz,
    };
    let mapped = map_geometry(&topology, std::slice::from_ref(&candidate))?;
    let molecule = Molecule {
        id: format!("solprop:{}", solute.id),
        dataset: options.dataset.name(),
        smiles: solute.smiles.clone(),
        name: None,
        elements: topology.elements,
        formal_charges: topology.formal_charges,
        bonds: topology.bonds,
        charges_ash,
        charges_ash_source,
        conformers: vec![Conformer {
            coords: to_nm(&mapped.coords),
            target: None,
            source: ConformerSource {
                path: Some(candidate.path),
                ..Default::default()
            },
        }],
        targets: Targets {
            dg_exp: Some(solute.dg_exp),
            dg_exp_unc: solute.dg_exp_unc,
        },
        notes: Vec::new(),
    };
    molecule.validate()?;
    Ok(molecule)
}

/// Prepares `solprop`.
pub(crate) fn prepare(options: &Options) -> Result<Report, String> {
    let path = options.data_path(TABLE);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "Cannot read {}: {e}. tools/data/solprop.py writes it.",
            path.display()
        )
    })?;
    let solutes = read_solutes(&text)?;
    let chosen = sample_indices(solutes.len(), options.limit);
    let charger = Charger::rosemary()?;
    let results: Vec<_> = chosen
        .par_iter()
        .map(|&i| process(&solutes[i], options, &charger))
        .collect();
    let mut writer = Writer::create(options, &charger, TABLE)?;
    let mut skips = Skips::default();
    for (&i, result) in chosen.iter().zip(results) {
        match result {
            Ok(molecule) => writer.molecule(&molecule)?,
            Err(skip) => skips.add_named(&solutes[i].id, &skip),
        }
    }
    writer.finish(chosen.len(), skips, Skips::default(), serde_json::json!({}))
}
