use std::collections::HashMap;
use std::io::Cursor;

use kekule::molecule::BondOrder;

use super::chem::{self, Charger, ConnectionTable, Topology};
use super::flexisol::{csv_fields, read_xyz, XyzStructure};
use super::freesolv::{fix_nitro, normalize_nitro_smiles};
use super::graph::{isomorphism, LabeledGraph, MatchFailure};
use super::ions::{
    apply_scales, deduplicate, fit_scale, ion_molecule, latin1, map_geometry, process, read_d2a,
    read_dissolve, read_ionsolv, rt_ln10_kcal, shared_proton_variants, standard_state_kcal,
    to_reference, Candidate, Cycle, Entry, Identity, Processed, Row, Source, D2A_UNC_KCAL,
    DISSOLVE_UNC_KCAL, PROTON_REF_KCAL,
};
use super::output::{
    check_charges, report_path, BondRecord, Conformer, ConformerSource, ConformerTarget, Molecule,
    Skips, Targets,
};
use super::riniker::{parse_forces, tag, RecordReader};
use super::solprop::read_solutes;
use super::{sample_indices, Dataset, Options, Skip};

/// A V2000 molfile; `atoms` are `(symbol, x, y, z)` as written, `bonds`
/// 1-based `(a, b, order)`.
fn molfile(
    atoms: &[(&str, f64, f64, f64)],
    bonds: &[(usize, usize, u8)],
    charges: &[(usize, i8)],
) -> String {
    let mut text = String::from("\n     RDKit          3D\n\n");
    text.push_str(&format!(
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        atoms.len(),
        bonds.len()
    ));
    for (symbol, x, y, z) in atoms {
        text.push_str(&format!(
            "{x:>10.4}{y:>10.4}{z:>10.4} {symbol:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n"
        ));
    }
    for (a, b, order) in bonds {
        text.push_str(&format!("{a:>3}{b:>3}{order:>3}  0\n"));
    }
    if !charges.is_empty() {
        text.push_str(&format!("M  CHG{:>3}", charges.len()));
        for (atom, charge) in charges {
            text.push_str(&format!(" {atom:>3} {charge:>3}"));
        }
        text.push('\n');
    }
    text.push_str("M  END\n");
    text
}

/// Ethanol with coordinates in nm (as the Riniker SDF writes them).
fn ethanol_nm() -> String {
    molfile(
        &[
            ("C", 0.1188, -0.0383, 0.0),
            ("C", 0.0, 0.0553, 0.0),
            ("O", -0.1187, -0.0247, 0.0),
            ("H", 0.2095, 0.0222, 0.0),
            ("H", 0.1165, -0.1025, 0.0884),
            ("H", 0.1165, -0.1025, -0.0884),
            ("H", 0.0022, 0.1192, 0.0885),
            ("H", 0.0022, 0.1192, -0.0885),
            ("H", -0.1945, 0.0356, 0.0),
        ],
        &[
            (1, 2, 1),
            (2, 3, 1),
            (1, 4, 1),
            (1, 5, 1),
            (1, 6, 1),
            (2, 7, 1),
            (2, 8, 1),
            (3, 9, 1),
        ],
        &[],
    )
}

fn sdf_record(block: &str, forces: &str, usage: &str, smiles: &str) -> String {
    format!("{block}>  <forces>  (1) \n{forces}\n\n>  <usage_flag>  (1) \n{usage}\n\n>  <SMILES>  (1) \n{smiles}\n\n$$$$\n")
}

const ETHANOL_FORCES: &str = "[[ 1.0, 2.0, 3.0],\n [-1.5e+01, 0.0, 2.5],\n [ 0.1, 0.2, 0.3],\n [ 0.0, 0.0, 0.0],\n [ 0.0, 0.0, 0.0],\n [ 0.0, 0.0, 0.0],\n [ 0.0, 0.0, 0.0],\n [ 0.0, 0.0, 0.0],\n [ 1.25e+02,-3.0, 0.0]]";

#[test]
fn records_are_framed_and_tagged_without_parsing() {
    let one = sdf_record(&ethanol_nm(), ETHANOL_FORCES, "train", "CCO");
    let two = sdf_record(&ethanol_nm(), ETHANOL_FORCES, "test", "OCC");
    // CRLF line ends, a blank record and a missing final delimiter.
    let text = format!(
        "{one}{}\n$$$$\n{}",
        two.replace('\n', "\r\n"),
        one.trim_end_matches("$$$$\n")
    );
    let records: Vec<(u64, String)> = RecordReader::new(Cursor::new(text.into_bytes()))
        .map(Result::unwrap)
        .collect();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].0, 1);
    assert_eq!(records[2].0, 3);
    assert_eq!(tag(&records[0].1, "SMILES"), Some("CCO"));
    assert_eq!(tag(&records[0].1, "usage_flag"), Some("train"));
    assert_eq!(tag(&records[1].1, "SMILES"), Some("OCC"));
    assert_eq!(tag(&records[1].1, "usage_flag"), Some("test"));
    assert_eq!(tag(&records[2].1, "SMILES"), Some("CCO"));
    assert_eq!(tag(&records[0].1, "missing"), None);
}

#[test]
fn forces_parse_from_python_lists() {
    let forces = parse_forces(ETHANOL_FORCES, 9).unwrap();
    assert_eq!(forces.len(), 9);
    assert_eq!(forces[1], [-15.0, 0.0, 2.5]);
    assert_eq!(forces[8], [125.0, -3.0, 0.0]);
    assert!(parse_forces(ETHANOL_FORCES, 8).is_err());
    assert!(parse_forces("[[1.0, x, 2.0]]", 1).is_err());
    assert!(parse_forces("[[1.0, nan, 2.0]]", 1).is_err());
}

#[test]
fn molfile_coordinates_are_read_as_written() {
    let document = kekule::molfile::parse_str(&ethanol_nm(), Default::default()).unwrap();
    let coords = chem::raw_positions(&document);
    assert_eq!(coords[0], [0.1188, -0.0383, 0.0]);
    assert_eq!(coords[8], [-0.1945, 0.0356, 0.0]);
    let table = ConnectionTable::from_molfile(&document).unwrap();
    assert_eq!(table.elements, vec![6, 6, 8, 1, 1, 1, 1, 1, 1]);
    assert_eq!(table.bonds.len(), 8);
    let (_, topology) = table.perceived().unwrap();
    assert_eq!(topology.elements, table.elements);
    assert!(topology.bonds.contains(&BondRecord(1, 2, 1, false)));
}

#[test]
fn missing_hydrogens_are_rejected() {
    // Ethanol without its hydrogens: the valence model would add them.
    let heavy = molfile(
        &[
            ("C", 0.0, 0.0, 0.0),
            ("C", 0.15, 0.0, 0.0),
            ("O", 0.2, 0.1, 0.0),
        ],
        &[(1, 2, 1), (2, 3, 1)],
        &[],
    );
    let document = kekule::molfile::parse_str(&heavy, Default::default()).unwrap();
    let table = ConnectionTable::from_molfile(&document).unwrap();
    let skip = table.perceived().unwrap_err();
    assert_eq!(skip.reason, "perception: implicit hydrogens");
}

#[test]
fn aromatic_bonds_keep_kekule_orders_and_flag() {
    let benzene = chem::molecule_from_smiles("c1ccccc1").unwrap();
    let topology = Topology::of(&benzene).unwrap();
    assert_eq!(topology.elements.len(), 12);
    let ring: Vec<&BondRecord> = topology.bonds.iter().filter(|b| b.3).collect();
    assert_eq!(ring.len(), 6);
    assert_eq!(ring.iter().filter(|b| b.2 == 2).count(), 3);
    assert_eq!(ring.iter().filter(|b| b.2 == 1).count(), 3);
}

#[test]
fn broken_nitro_groups_are_charge_separated() {
    let nitromethane = molfile(
        &[
            ("C", 0.0, 0.0, 0.0),
            ("N", 1.49, 0.0, 0.0),
            ("O", 2.09, 1.07, 0.0),
            ("O", 2.09, -1.07, 0.0),
            ("H", -0.35, 1.03, 0.0),
            ("H", -0.35, -0.51, 0.89),
            ("H", -0.35, -0.51, -0.89),
        ],
        &[
            (1, 2, 1),
            (2, 3, 1),
            (2, 4, 1),
            (1, 5, 1),
            (1, 6, 1),
            (1, 7, 1),
        ],
        &[(3, -1), (4, -1)],
    );
    let document = kekule::molfile::parse_str(&nitromethane, Default::default()).unwrap();
    let mut table = ConnectionTable::from_molfile(&document).unwrap();
    assert_eq!(table.formal_charge(), -2);
    assert_eq!(fix_nitro(&mut table), 1);
    assert_eq!(table.formal_charge(), 0);
    assert_eq!(table.formal_charges[..4], [0, 1, 0, -1]);
    assert_eq!(table.bonds[1], (1, 2, BondOrder::Double));
    assert_eq!(table.bonds[2], (1, 3, BondOrder::Single));
    // A second pass finds nothing; the fixed table is valid chemistry.
    assert_eq!(fix_nitro(&mut table), 0);
    table.perceived().unwrap();
    let smiles = Topology::of(&chem::molecule_from_smiles("C[N+](=O)[O-]").unwrap()).unwrap();
    assert!(isomorphism(&smiles.graph(), &table.graph()).is_ok());
    // FreeSolv's two pentavalent nitro SMILES.
    let normalized = normalize_nitro_smiles("c1cc(ccc1N)N(=O)=O");
    assert_eq!(normalized, "c1cc(ccc1N)[N+](=O)[O-]");
    assert!(chem::molecule_from_smiles("c1cc(ccc1N)N(=O)=O").is_err());
    assert!(chem::molecule_from_smiles(&normalized).is_ok());
}

#[test]
fn isomorphism_maps_permuted_graphs() {
    // Isobutanol heavy atoms + one H, permuted.
    let labels = vec![6, 6, 6, 6, 8, 1];
    let edges = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)];
    let pattern = LabeledGraph::new(labels.clone(), edges);
    let permutation = [3, 5, 0, 1, 2, 4];
    let mut target_labels = vec![0; 6];
    for (i, &p) in permutation.iter().enumerate() {
        target_labels[p] = labels[i];
    }
    let target = LabeledGraph::new(
        target_labels,
        edges.iter().map(|&(a, b)| (permutation[a], permutation[b])),
    );
    let mapping = isomorphism(&pattern, &target).unwrap();
    for &(a, b) in &edges {
        assert!(target.edge_count() == 5);
        let (x, y) = (mapping[a], mapping[b]);
        assert!(
            edges
                .iter()
                .any(|&(c, d)| (permutation[c], permutation[d]) == (x, y)
                    || (permutation[c], permutation[d]) == (y, x)),
            "edge {a}-{b} maps to a non-edge"
        );
    }
    // Same counts, different connectivity: n-butanol vs isobutanol.
    let linear = LabeledGraph::new(labels.clone(), [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
    assert_eq!(
        isomorphism(&pattern, &linear),
        Err(MatchFailure::Connectivity)
    );
    let fewer = LabeledGraph::new(labels.clone(), [(0, 1), (1, 2), (1, 3), (3, 4)]);
    assert_eq!(isomorphism(&pattern, &fewer), Err(MatchFailure::BondCount));
    let other = LabeledGraph::new(vec![6, 6, 6, 6, 7, 1], edges);
    assert_eq!(isomorphism(&pattern, &other), Err(MatchFailure::Labels));
}

#[test]
fn isomorphism_handles_symmetric_molecules() {
    // Perfluorohexane, all hydrogens of a large symmetric molecule.
    let molecule =
        chem::molecule_from_smiles("FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F").unwrap();
    let graph = Topology::of(&molecule).unwrap().graph();
    let mapping = isomorphism(&graph, &graph).unwrap();
    assert_eq!(mapping.len(), graph.len());
}

#[test]
fn xyz_conformers_map_onto_the_smiles_order() {
    // Ethanol in angstrom with the atoms in an order unlike the SMILES.
    let xyz = "9\nshuffled\nH -1.9450 0.3561 0.0000\nO -1.1867 -0.2472 0.0000\nH 0.0219 1.1923 0.8848\nC 0.0000 0.5526 0.0000\nH 0.0219 1.1923 -0.8848\nC 1.1879 -0.3829 0.0000\nH 2.0952 0.2223 0.0000\nH 1.1653 -1.0249 0.8835\nH 1.1653 -1.0249 -0.8835\n";
    let structure = read_xyz(xyz).unwrap();
    let (graph, coords) = (structure.graph(), &structure.coords);
    assert_eq!(graph.edge_count(), 8);
    let smiles = Topology::of(&chem::molecule_from_smiles("CCO").unwrap()).unwrap();
    let mapping = isomorphism(&smiles.graph(), &graph).unwrap();
    // SMILES order: C, C, O, then hydrogens.
    assert_eq!(coords[mapping[0]], [1.1879, -0.3829, 0.0]);
    assert_eq!(coords[mapping[1]], [0.0, 0.5526, 0.0]);
    assert_eq!(coords[mapping[2]], [-1.1867, -0.2472, 0.0]);
}

#[test]
fn csv_fields_follow_quoting() {
    assert_eq!(
        csv_fields(r#"a,"b, c",d"#),
        vec!["a".to_owned(), "b, c".to_owned(), "d".to_owned()]
    );
    assert_eq!(csv_fields(r#""x ""y""",,"#), vec!["x \"y\"", "", ""]);
}

#[test]
fn subsets_are_fixed_sorted_and_bounded() {
    // riniker-train and its split depend on this choice.
    assert_eq!(
        sample_indices(100, Some(10)),
        [0, 1, 21, 35, 38, 39, 55, 72, 79, 95]
    );
    assert_eq!(sample_indices(5, Some(10)), vec![0, 1, 2, 3, 4]);
    assert_eq!(sample_indices(3, None), vec![0, 1, 2]);
}

#[test]
fn options_parse() {
    let args = ["riniker-train", "--limit", "5", "--data", "D"].map(str::to_owned);
    let options = Options::parse(&args, None).unwrap();
    assert_eq!(options.dataset, Dataset::RinikerTrain);
    assert_eq!(options.limit, Some(5));
    assert_eq!(
        options.out,
        std::path::Path::new("D")
            .join("prepared")
            .join("riniker-train.jsonl.gz")
    );
    let defaults = Options::parse(&["riniker-train".to_owned()], Some("E".to_owned())).unwrap();
    assert_eq!(defaults.limit, Some(20_000));
    assert_eq!(defaults.data, std::path::PathBuf::from("E"));
    assert_eq!(
        Options::parse(&["freesolv".to_owned()], Some("E".to_owned()))
            .unwrap()
            .limit,
        None
    );
    // Without ALPBFF_DATA or --data there is no data directory.
    let error = Options::parse(&["freesolv".to_owned()], None).unwrap_err();
    assert!(
        error.contains("set ALPBFF_DATA or pass --data DIR"),
        "{error}"
    );
    assert!(Options::parse(&["nope".to_owned()], None).is_err());
    assert!(Options::parse(&["freesolv".to_owned(), "--limit".to_owned()], None).is_err());
    assert!(Options::parse(&[], None).is_err());
    assert_eq!(
        report_path(std::path::Path::new("x/freesolv.jsonl.gz")),
        std::path::Path::new("x/freesolv.report.json")
    );
}

#[test]
fn records_validate_and_serialise() {
    let mut molecule = Molecule {
        id: "m".into(),
        dataset: "freesolv",
        smiles: "[H][H]".into(),
        name: None,
        elements: vec![1, 1],
        formal_charges: vec![0, 0],
        bonds: vec![BondRecord(0, 1, 1, false)],
        charges_ash: vec![0.1, -0.1],
        charges_ash_source: "inference",
        conformers: vec![Conformer {
            coords: vec![[0.0; 3], [0.074, 0.0, 0.0]],
            target: Some(ConformerTarget {
                mean_force: vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            }),
            source: ConformerSource {
                record: Some(4),
                ..Default::default()
            },
        }],
        targets: Targets {
            dg_exp: Some(1.0),
            dg_exp_unc: None,
        },
        notes: vec![],
    };
    molecule.validate().unwrap();
    let json: serde_json::Value = serde_json::to_value(&molecule).unwrap();
    assert_eq!(json["bonds"], serde_json::json!([[0, 1, 1, false]]));
    assert_eq!(
        json["conformers"][0]["source"],
        serde_json::json!({"record": 4})
    );
    assert_eq!(json["conformers"][0]["target"]["mean_force"][1][0], -1.0);
    assert_eq!(json["targets"]["dg_exp_unc"], serde_json::Value::Null);

    molecule.charges_ash[0] = 0.2;
    assert_eq!(
        molecule.validate().unwrap_err().reason,
        "validation: Ash charge sum"
    );
    molecule.charges_ash[0] = 0.1;
    molecule.conformers[0].coords[1][2] = f64::NAN;
    assert!(molecule.validate().is_err());
    molecule.conformers[0].coords[1][2] = 0.0;
    molecule.conformers[0]
        .target
        .as_mut()
        .unwrap()
        .mean_force
        .pop();
    assert!(molecule.validate().is_err());
    assert!(check_charges(&[0.5, 0.49995], 1.0).is_ok());
    assert!(check_charges(&[0.5, 0.4998], 1.0).is_err());
}

#[test]
fn ash_charges_sum_to_the_formal_charge() {
    let acetate = chem::molecule_from_smiles("CC(=O)[O-]").unwrap();
    let siloxane = chem::molecule_from_smiles("C[Si](C)(C)O[Si](C)(C)C").unwrap();
    let rosemary = Charger::rosemary().unwrap();
    for charger in [&Charger::ash().unwrap(), &rosemary] {
        let (charges, _) = charger.charges(&acetate).unwrap();
        assert_eq!(charges.len(), 7);
        let sum: f64 = charges.iter().sum();
        assert!((sum + 1.0).abs() < 1e-4, "sum {sum}");
    }
    // Rosemary's missing parameters leave the siloxanes out of FlexiSol.
    assert_eq!(
        rosemary.charges(&siloxane).unwrap_err().reason,
        "parameterize: Unparameterized"
    );
}

#[test]
fn skip_examples_name_the_molecule() {
    let mut skips = Skips::default();
    skips.add_named("mobley_1", &Skip::new("reason", "Bad bond."));
    skips.add_named("mobley_2", &Skip::new("reason", "mobley_2 has a bad bond."));
    assert_eq!(skips.counts["reason"], 2);
    assert_eq!(
        skips.examples["reason"],
        ["mobley_1: Bad bond.", "mobley_2 has a bad bond."]
    );
    assert_eq!(skips.total(), 2);
}

// ---------------------------------------------------------------------------
// Aqueous ions (synthetic inputs only)
// ---------------------------------------------------------------------------

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

/// Acetate in angstrom, atoms in an order unlike the SMILES `CC(=O)[O-]`
/// (C, C, O, O, H, H, H).
const ACETATE: &str = "7\n-1 1\nO 2.15 1.08 0.0\nH -0.36 1.03 0.0\nC 1.52 0.0 0.0\nH -0.36 -0.51 0.89\nC 0.0 0.0 0.0\nO 2.15 -1.08 0.0\nH -0.36 -0.51 -0.89\n";

/// Methylammonium in angstrom.
const METHYLAMMONIUM: &str = "8\n1 1\nC 0.0 0.0 0.0\nN 1.49 0.0 0.0\nH -0.36 1.03 0.0\nH -0.36 -0.51 0.89\nH -0.36 -0.51 -0.89\nH 1.85 0.97 0.0\nH 1.85 -0.48 0.84\nH 1.85 -0.48 -0.84\n";

/// A geometry held in memory.
fn xyz_text(set: &'static str, xyz: &str) -> Candidate {
    Candidate {
        set,
        conformer: None,
        path: format!("test/{set}"),
        xyz: xyz.to_owned(),
    }
}

/// An ion entry with a fixed cycle (ion value -80 kcal/mol).
fn ion_entry(source: Source, key: &str, smiles: &str, charge: i8, xyz: &[&str]) -> Entry {
    Entry {
        source,
        key: key.to_owned(),
        name: None,
        smiles: smiles.to_owned(),
        charge,
        cycle: Cycle {
            pka: 4.0,
            dg_gas: 340.0,
            dg_neutral: -6.0,
            dg_ion: -80.0,
        },
        unc_kcal: 2.0,
        geometries: xyz.iter().map(|x| xyz_text("xyz_ion", x)).collect(),
    }
}

#[test]
fn the_ion_dataset_is_named_ions() {
    assert_eq!(Dataset::parse("ions"), Some(Dataset::Ions));
    assert_eq!(Dataset::Ions.name(), "ions");
}

#[test]
fn proton_cycles_close_for_anions_and_cations() {
    // RT ln 24.46 and RT ln 10 at 298.15 K.
    assert!(close(standard_state_kcal(), 1.8942, 1e-4));
    assert!(close(rt_ln10_kcal(), 1.3642, 1e-4));
    // An anion derived with dG_solv(H+) = -254.3 kcal/mol.
    let p = -254.3;
    let (pka, gas, neutral) = (4.0, 340.0, -7.0);
    let x = rt_ln10_kcal() * pka - gas - standard_state_kcal() + neutral;
    let anion = Cycle {
        pka,
        dg_gas: gas,
        dg_neutral: neutral,
        dg_ion: x - p,
    };
    assert!(close(anion.apparent_proton(-1), p, 1e-12));
    // On the reference scale the anion is 11.6 kcal/mol less negative: the
    // value its cycle gives with P_ref.
    let reference = to_reference(anion.dg_ion, -1, p);
    assert!(close(reference, anion.dg_ion + 11.6, 1e-9));
    assert!(close(reference, x - PROTON_REF_KCAL, 1e-9));
    // A cation (BH+ -> B + H+) derived with -262.75 kcal/mol.
    let p = -262.75;
    let (pka, gas, neutral) = (10.0, 215.0, -4.0);
    let cation = Cycle {
        pka,
        dg_gas: gas,
        dg_neutral: neutral,
        dg_ion: p + neutral + gas + standard_state_kcal() - rt_ln10_kcal() * pka,
    };
    assert!(close(cation.apparent_proton(1), p, 1e-12));
    let reference = to_reference(cation.dg_ion, 1, p);
    assert!(close(reference, cation.dg_ion - 3.15, 1e-9));
    assert!(close(
        reference,
        PROTON_REF_KCAL + neutral + gas + standard_state_kcal() - rt_ln10_kcal() * pka,
        1e-9
    ));
    // A value already on the reference scale is unchanged.
    assert_eq!(to_reference(-70.0, 1, PROTON_REF_KCAL), -70.0);
}

#[test]
fn proton_scales_drop_outliers_and_stop_on_a_wide_spread() {
    let fit = fit_scale(&[-254.30, -254.32, -254.28, -253.70, -254.30]).unwrap();
    assert_eq!(fit.outliers, vec![3]);
    assert_eq!(fit.kept, 4);
    assert!(close(fit.proton_kcal, -254.30, 1e-9));
    assert!(fit.sd_kcal < 0.02);
    assert_eq!(fit.beyond_spread_limit, 0);
    assert!(fit_scale(&[]).is_none());

    // Rows of two sources: the outlier becomes a skip, the rest stay.
    let mut rows: Vec<Row> = [(-254.30, "1"), (-254.31, "2"), (-250.0, "3")]
        .into_iter()
        .map(|(p, key)| {
            let mut e = ion_entry(Source::D2a, key, "CC(=O)[O-]", -1, &[]);
            e.cycle.dg_ion += e.cycle.apparent_proton(-1) - p;
            Row {
                source: Source::D2a,
                id: format!("d2a:{key}"),
                result: Ok(e),
            }
        })
        .collect();
    rows.push(Row {
        source: Source::Dissolve,
        id: "dissolve:9".into(),
        result: Err(Skip::new(
            "missing values",
            "Column \"Water_pka\" is empty.",
        )),
    });
    let fits = apply_scales(&mut rows).unwrap();
    let d2a = fits[2].as_ref().unwrap();
    assert!(close(d2a.proton_kcal, -254.305, 1e-9));
    assert!(fits[0].is_none() && fits[1].is_none());
    assert!(rows[0].result.is_ok() && rows[1].result.is_ok());
    assert_eq!(
        rows[2].result.as_ref().unwrap_err().reason,
        "proton scale: cycle off the source mean"
    );

    // A source whose cycles disagree by more than the spread limit.
    let mut wide: Vec<Row> = [-254.0, -254.2, -254.4, -254.1, -254.3]
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            let mut e = ion_entry(Source::IonSolv, &i.to_string(), "C[NH3+]", 1, &[]);
            e.cycle.dg_ion += p - e.cycle.apparent_proton(1);
            Row {
                source: Source::IonSolv,
                id: format!("ionsolv:{i}"),
                result: Ok(e),
            }
        })
        .collect();
    let message = apply_scales(&mut wide).unwrap_err();
    assert!(message.contains("standard deviation"), "{message}");
}

/// The DISSOLVE header (column names only).
const DISSOLVE_HEADER: &str = "Number,IUPAC-Name,Charge,Molecular Formula,SMILES neutral,SMILES Ion,Water,DMSO,MeCN,MeOH,Water,DMSO,MeCN,MeOH,dG_gas,Water_neutral,DMSO_neutral,MeCN_neutral,MeOH_neutral,Water_neutral_ref,Water_pka,DMSO_pka,MeCN_pka,MeOH_pka,Water_pka_ref,DMSO_pka_ref,MeCN_pka_Ref,MeOH_pka_ref,References";

/// A DISSOLVE line from number, name, charge, ion SMILES, water value, gas,
/// neutral and pKa; `references` ends the line.
fn dissolve_line(cells: [&str; 8], references: &str) -> String {
    let [number, name, charge, smiles, water, gas, neutral, pka] = cells;
    format!(
        "{number},{name},{charge},X,N,{smiles},{water},,,,1,,,,{gas},{neutral},,,,53,{pka},,,,50,,,,{references}"
    )
}

#[test]
fn dissolve_is_read_as_latin1_by_position() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(DISSOLVE_HEADER.as_bytes());
    bytes.extend_from_slice(b"\r\n");
    let lines = [
        dissolve_line(
            [
                "1",
                "acetic acid",
                "-1",
                "CC(=O)[O-]",
                "-77.0",
                "348.0",
                "-6.7",
                "4.8",
            ],
            "\"1. M\u{fc}ller, A.; Ros\u{e9}s, M.\"",
        ),
        dissolve_line(["2", "no water", "1", "C[NH3+]", "", "200", "-4", "10"], ""),
        dissolve_line(["3", "no pKa", "1", "C[NH3+]", "-70", "200", "-4", ""], ""),
        dissolve_line(
            ["4", "dication", "2", "C[NH3+]", "-70", "200", "-4", "10"],
            "",
        ),
        dissolve_line(
            ["5", "letter", "1", "C[NH3+]", "-70", "two", "-4", "10"],
            "",
        ),
    ];
    for line in &lines {
        // Every character is below U+0100: one latin-1 byte each.
        bytes.extend(line.chars().map(|c| u8::try_from(u32::from(c)).unwrap()));
        bytes.extend_from_slice(b"\r\n");
    }
    assert!(String::from_utf8(bytes.clone()).is_err());
    let text = latin1(&bytes);
    assert!(text.contains("M\u{fc}ller") && text.contains("Ros\u{e9}s"));

    let geometries =
        HashMap::from([("1".to_owned(), vec![xyz_text("charged_molecules", ACETATE)])]);
    let table = read_dissolve(&text, &geometries).unwrap();
    assert_eq!(table.lines, 5);
    assert_eq!(table.not_water, 1);
    assert_eq!(table.rows.len(), 4);
    let first = table.rows[0].result.as_ref().unwrap();
    assert_eq!(table.rows[0].id, "dissolve:1");
    assert_eq!(first.name.as_deref(), Some("acetic acid"));
    assert_eq!(first.smiles, "CC(=O)[O-]");
    assert_eq!(first.charge, -1);
    assert_eq!(
        first.cycle,
        Cycle {
            pka: 4.8,
            dg_gas: 348.0,
            dg_neutral: -6.7,
            dg_ion: -77.0
        }
    );
    assert_eq!(first.unc_kcal, DISSOLVE_UNC_KCAL);
    assert_eq!(first.geometries.len(), 1);
    let reasons: Vec<&str> = table.rows[1..]
        .iter()
        .map(|r| r.result.as_ref().unwrap_err().reason.as_str())
        .collect();
    assert_eq!(
        reasons,
        ["missing values", "charge not +1 or -1", "invalid value"]
    );
    // A table whose columns moved is refused.
    let moved = text.replacen("Water_pka", "Water_pKa", 1);
    assert!(read_dissolve(&moved, &geometries).is_err());
}

#[test]
fn ionsolv_and_d2a_tables_are_read() {
    let ionsolv = "\u{feff}id,smiles,dGsolv,dGsolv_error,gas_acidity,gas_acidity_error,gas_acidity_source,dG_neutral,dG_neutral_error,pKa,pKa_error,pKa_source,dG_proton_error,charge,ion_functional_group,InChI_fixedH\n\
         c0,C[NH3+],-70.0,2.4,214.0,2.0,nist,-4.5,0.0,10.6,0.1,iupac_pka,0.4,cation,aminium,\"InChI=1/x,y\"\n\
         a0,CC(=O)[O-],-77.0,2.5,341.0,2.0,nist,-6.7,0.0,,0.1,iupac_pka,0.4,anion,carboxylate,\"InChI=1/z\"\n\
         a1,CC(=O)[O-],-77.0,2.5,341.0,2.0,nist,-6.7,0.0,4.8,0.1,iupac_pka,0.4,zwitterion,carboxylate,\"\"\n";
    let geometries = HashMap::from([(
        "c0".to_owned(),
        vec![
            xyz_text("smd_solvent", METHYLAMMONIUM),
            xyz_text("smd_gas", METHYLAMMONIUM),
        ],
    )]);
    let table = read_ionsolv(ionsolv, &geometries).unwrap();
    assert_eq!(table.rows.len(), 3);
    let c0 = table.rows[0].result.as_ref().unwrap();
    assert_eq!(table.rows[0].id, "ionsolv:c0");
    assert_eq!(c0.charge, 1);
    assert_eq!(c0.name.as_deref(), Some("aminium"));
    assert_eq!(c0.unc_kcal, 2.4);
    assert_eq!(c0.cycle.dg_gas, 214.0);
    assert_eq!(c0.geometries[1].set, "smd_gas");
    assert_eq!(
        table.rows[1].result.as_ref().unwrap_err().reason,
        "missing values"
    );
    assert_eq!(
        table.rows[2].result.as_ref().unwrap_err().reason,
        "invalid value"
    );
    assert!(read_ionsolv("id,smiles\nc0,C\n", &geometries).is_err());

    let d2a = "key,anion_smiles,reaction_smiles,solvent_smiles,dG_solv_ion,dG_solv_neutral,pKa,pKa_source,dG_gas,dG_solv_ion_cosmo\n\
         0,CC(=O)[O-],CC(=O)O>>CC(=O)[O-],CS(C)=O,-60.0,-8.0,12.0,ibond,348.0,-55.0\n\
         0,CC(=O)[O-],CC(=O)O>>CC(=O)[O-],O,-89.0,-6.7,4.8,ibond,348.0,-75.0\n\
         7,C[O-],CO>>C[O-],O,-95.0,-5.0,15.5,ibond,380.0,-90.0\n";
    let xyz_info = serde_json::json!({"0": {"smiles": "CC(=O)O", "charged_sm": "CC(=O)[O-]", "xyz_neutral": "", "xyz_ion": ACETATE}});
    let table = read_d2a(d2a, &xyz_info).unwrap();
    assert_eq!((table.lines, table.not_water, table.rows.len()), (3, 1, 2));
    let acetate = table.rows[0].result.as_ref().unwrap();
    assert_eq!(table.rows[0].id, "d2a:0");
    assert_eq!(acetate.name.as_deref(), Some("CC(=O)[O-]"));
    assert_eq!(acetate.charge, -1);
    assert_eq!(acetate.unc_kcal, D2A_UNC_KCAL);
    assert_eq!(acetate.cycle.dg_ion, -89.0);
    assert_eq!(acetate.geometries[0].set, "xyz_ion");
    assert_eq!(
        acetate.geometries[0].path,
        "raw/anion2025/data/data/xyz_info.json#0"
    );
    // Key 7 has no geometry; that is decided when it is processed.
    assert!(table.rows[1].result.as_ref().unwrap().geometries.is_empty());
}

#[test]
fn ions_are_prepared_on_the_reference_scale() {
    let charger = Charger::rosemary().unwrap();
    let acetate = ion_entry(Source::D2a, "0", "CC(=O)[O-]", -1, &[ACETATE]);
    let p = -254.3;
    let record = process(5, &acetate, p, &charger).unwrap();
    let molecule = &record.molecule;
    assert_eq!(molecule.id, "d2a:0");
    assert_eq!(molecule.dataset, "ions");
    assert_eq!(molecule.elements, vec![6, 6, 8, 8, 1, 1, 1]);
    assert_eq!(
        molecule
            .formal_charges
            .iter()
            .map(|&q| i32::from(q))
            .sum::<i32>(),
        -1
    );
    let sum: f64 = molecule.charges_ash.iter().sum();
    assert!(close(sum, -1.0, 1e-6), "Ash charges sum to {sum}");
    let targets = &molecule.targets;
    let shift = (p - PROTON_REF_KCAL) * 4.184;
    assert!(close(targets.dg_exp.unwrap(), -80.0 * 4.184 + shift, 1e-9));
    assert!(close(targets.dg_exp_unc.unwrap(), 2.0 * 4.184, 1e-12));
    let conformer = &molecule.conformers[0];
    assert_eq!(record.geometry, "xyz_ion");
    assert_eq!(conformer.source.path.as_deref(), Some("test/xyz_ion"));
    // SMILES order: methyl C, carboxyl C, then O; nm.
    assert!(close(conformer.coords[0][0], 0.0, 1e-12));
    assert!(close(conformer.coords[1][0], 0.152, 1e-12));
    assert!(close(conformer.coords[2][0], 0.215, 1e-12));
    assert!(!record.fallback && !record.shared_proton);

    // A cation whose first geometry is another molecule falls back.
    let mut cation = ion_entry(
        Source::IonSolv,
        "c0",
        "C[NH3+]",
        1,
        &[ACETATE, METHYLAMMONIUM],
    );
    cation.geometries[1].set = "smd_gas";
    cation.geometries[1].conformer = Some(2);
    let record = process(0, &cation, PROTON_REF_KCAL, &charger).unwrap();
    assert!(record.fallback);
    assert_eq!(record.geometry, "smd_gas");
    assert!(record.molecule.notes[0].starts_with("geometry smd_gas conformer 2"));
    assert_eq!(record.molecule.targets.dg_exp, Some(-80.0 * 4.184));
}

#[test]
fn ions_are_skipped_with_a_reason() {
    let charger = Charger::rosemary().unwrap();
    let reason = |smiles: &str, charge: i8, xyz: &[&str]| {
        process(
            0,
            &ion_entry(Source::D2a, "k", smiles, charge, xyz),
            -254.3,
            &charger,
        )
        .unwrap_err()
        .reason
    };
    assert_eq!(
        reason("CC(=O)[O-].[Na+]", -1, &[ACETATE]),
        "multiple fragments"
    );
    assert_eq!(
        reason("C[Se-]", -1, &[ACETATE]),
        "element outside H C N O F P S Cl Br I"
    );
    assert_eq!(
        reason("C[Si](C)(C)C(=O)[O-]", -1, &[ACETATE]),
        "element outside H C N O F P S Cl Br I"
    );
    assert_eq!(
        reason("[O-]C(=O)CC(=O)[O-]", -1, &[ACETATE]),
        "charge not +1 or -1"
    );
    assert_eq!(
        reason("CC(=O)[O-]", 1, &[ACETATE]),
        "charge does not match the source"
    );
    assert_eq!(reason("CC(=O)[O-]", -1, &[]), "missing geometry");
    assert_eq!(
        reason("CC(=O)[O-]", -1, &[METHYLAMMONIUM]),
        "xyz does not match the SMILES: atom count differs"
    );
    // Hydroxymethanolate (6 atoms) against acetate's 7.
    assert_eq!(
        reason("OC[O-]", -1, &[ACETATE]),
        "xyz does not match the SMILES: atom count differs"
    );
    assert!(ion_molecule("C[NH3+]").is_ok());
}

/// A processed record of `smiles` for de-duplication (no geometry or
/// parameters needed).
fn ion_record(source: Source, row: usize, smiles: &str, dg: f64) -> Processed {
    let molecule = chem::molecule_from_smiles(smiles).unwrap();
    let topology = Topology::of(&molecule).unwrap();
    Processed {
        row,
        source,
        identity: Identity::of(&topology),
        molecule: Molecule {
            id: format!("{}:{row}", source.name()),
            dataset: "ions",
            smiles: smiles.to_owned(),
            name: None,
            elements: topology.elements,
            formal_charges: topology.formal_charges,
            bonds: topology.bonds,
            charges_ash: vec![],
            charges_ash_source: "inference",
            conformers: vec![],
            targets: Targets {
                dg_exp: Some(dg),
                dg_exp_unc: None,
            },
            notes: vec![],
        },
        geometry: "xyz_ion",
        fallback: false,
        shared_proton: false,
    }
}

#[test]
fn ion_duplicates_keep_the_higher_priority_source() {
    // Out of order on purpose. Aromatic and Kekule benzoate are one
    // molecule; E and Z hydrogen fumarate and maleate share one graph.
    let records = vec![
        ion_record(Source::D2a, 30, "O=C([O-])c1ccccc1", -300.0),
        ion_record(Source::D2a, 31, "O=C(O)/C=C/C(=O)[O-]", -310.0),
        ion_record(Source::D2a, 32, "O=C(O)/C=C\\C(=O)[O-]", -330.0),
        ion_record(Source::Dissolve, 20, "[O-]C(=O)C1=CC=CC=C1", -296.0),
        ion_record(Source::IonSolv, 3, "C[NH3+]", -290.0),
        ion_record(Source::IonSolv, 2, "[O-]C(=O)C1=CC=CC=C1", -295.0),
        ion_record(Source::Dissolve, 21, "C[NH2+]C", -280.0),
        ion_record(Source::D2a, 33, "O=C([O-])c1ccccc1O", -320.0),
    ];
    let result = deduplicate(records);
    let kept: Vec<&str> = result.kept.iter().map(|r| r.molecule.id.as_str()).collect();
    assert_eq!(
        kept,
        [
            "ionsolv:2",
            "ionsolv:3",
            "dissolve:21",
            "d2a:31",
            "d2a:32",
            "d2a:33"
        ]
    );
    let dropped: Vec<(&str, &str)> = result
        .dropped
        .iter()
        .map(|d| (d.id.as_str(), d.kept.as_str()))
        .collect();
    assert_eq!(
        dropped,
        [("dissolve:20", "ionsolv:2"), ("d2a:30", "ionsolv:2")]
    );
    assert_eq!(result.dropped[1].dg, -300.0);
    assert_eq!(result.dropped[1].kept_dg, -295.0);
    assert_eq!(result.differences["ionsolv/dissolve"], vec![-1.0]);
    assert_eq!(result.differences["ionsolv/d2a"], vec![-5.0]);
    assert_eq!(result.differences["dissolve/d2a"], vec![-4.0]);
    assert_eq!(result.within_source["d2a/d2a"], vec![-20.0]);
    assert_eq!(
        result.kept[0].molecule.notes,
        ["same molecule as dissolve:20, d2a:30 (dropped)"]
    );
    assert_eq!(
        result.kept[4].molecule.notes,
        ["same graph (stereo aside) as d2a:31, kept as a separate record"]
    );
}

#[test]
fn shared_protons_are_assigned_as_in_the_smiles() {
    // O-H-O with the hydrogen 1.0 and 1.2 A from the oxygens.
    let structure = XyzStructure {
        labels: vec![8, 1, 8],
        bonds: vec![(1, 2), (0, 1)],
        coords: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.2, 0.0, 0.0]],
    };
    assert_eq!(
        shared_proton_variants(&structure),
        vec![vec![(0, 1)], vec![(1, 2)]]
    );
    let unshared = XyzStructure {
        bonds: vec![(0, 1)],
        ..structure
    };
    assert!(shared_proton_variants(&unshared).is_empty());

    // Ethylene glycol monoanion with the hydroxyl proton between the two
    // oxygens (1.15 and 1.24 A), as gas-phase optimizations can leave it.
    let xyz = "9\n-1 1\nO -1.15 -0.68 0.0\nC -0.77 0.63 0.0\nC 0.77 0.63 0.0\nO 1.15 -0.68 0.0\nH -0.05 -1.0 0.0\nH -1.15 1.15 0.89\nH -1.15 1.15 -0.89\nH 1.15 1.15 0.89\nH 1.15 1.15 -0.89\n";
    let graph = read_xyz(xyz).unwrap().graph();
    assert_eq!(graph.edge_count(), 9, "the shared H is bonded twice");
    let topology = Topology::of(&chem::molecule_from_smiles("OCC[O-]").unwrap()).unwrap();
    let mapped = map_geometry(&topology, &[xyz_text("x", xyz)]).unwrap();
    assert!(mapped.shared_proton);
    assert_eq!(mapped.index, 0);
    assert!(mapped.failures.is_empty());
    assert_eq!(mapped.coords.len(), 9);
    // The SMILES hydroxyl O (atom 0) keeps the shared H at 1.15 A.
    assert_eq!(mapped.coords[0], [-1.15, -0.68, 0.0]);
}

#[test]
fn solprop_tables_are_read_by_column() {
    let text = "id,smiles,dg_exp,dg_exp_unc\nAAA,CCO,-20.5,0.8\nBBB,CC,7.6,\n";
    let solutes = read_solutes(text).unwrap();
    assert_eq!(
        (solutes[0].dg_exp, solutes[0].dg_exp_unc),
        (-20.5, Some(0.8))
    );
    assert_eq!((&*solutes[1].smiles, solutes[1].dg_exp_unc), ("CC", None));
    for bad in ["id,smiles\n", "id,smiles,dg_exp,dg_exp_unc\nA,C,,\n"] {
        assert!(read_solutes(bad).is_err());
    }
}
