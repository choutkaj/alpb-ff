//! `alpbff-prepare` end to end on tiny inline datasets laid out like the
//! real data directory (never the downloaded files).

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde_json::Value;

/// A fresh data directory under the target's temporary directory.
fn data_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("prepare-{name}"));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn write_gz(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut encoder = GzEncoder::new(
        std::fs::File::create(path).unwrap(),
        flate2::Compression::default(),
    );
    encoder.write_all(text.as_bytes()).unwrap();
    encoder.finish().unwrap();
}

/// Runs `alpbff-prepare <dataset> --data <data> <extra...>` and returns the
/// header and records of the output and the report.
fn prepare(data: &Path, dataset: &str, extra: &[&str]) -> (Value, Vec<Value>, Value) {
    let out = data.join("prepared").join(format!("{dataset}.jsonl.gz"));
    let output = Command::new(env!("CARGO_BIN_EXE_alpbff-prepare"))
        .arg(dataset)
        .arg("--data")
        .arg(data)
        .arg("--threads")
        .arg("2")
        .args(extra)
        .env_remove("ALPBFF_DATA")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "alpbff-prepare {dataset} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let reader = BufReader::new(GzDecoder::new(std::fs::File::open(&out).unwrap()));
    let mut lines = reader
        .lines()
        .map(|l| serde_json::from_str::<Value>(&l.unwrap()).unwrap());
    let header = lines.next().unwrap();
    let records = lines.collect();
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(data.join("prepared").join(format!("{dataset}.report.json")))
            .unwrap(),
    )
    .unwrap();
    (header, records, report)
}

/// A V2000 molfile; atoms `(symbol, x, y, z)` as written, bonds 1-based.
fn molfile(
    atoms: &[(&str, [f64; 3])],
    bonds: &[(usize, usize, u8)],
    charges: &[(usize, i8)],
) -> String {
    let mut text = String::from("\n     RDKit          3D\n\n");
    text.push_str(&format!(
        "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        atoms.len(),
        bonds.len()
    ));
    for (symbol, [x, y, z]) in atoms {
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

/// Ethanol in angstrom: C, C, O, then six hydrogens.
const ETHANOL: [(&str, [f64; 3]); 9] = [
    ("C", [1.1879, -0.3829, 0.0]),
    ("C", [0.0, 0.5526, 0.0]),
    ("O", [-1.1867, -0.2472, 0.0]),
    ("H", [2.0952, 0.2223, 0.0]),
    ("H", [1.1653, -1.0249, 0.8835]),
    ("H", [1.1653, -1.0249, -0.8835]),
    ("H", [0.0219, 1.1923, 0.8848]),
    ("H", [0.0219, 1.1923, -0.8848]),
    ("H", [-1.9450, 0.3561, 0.0]),
];
const ETHANOL_BONDS: [(usize, usize, u8); 8] = [
    (1, 2, 1),
    (2, 3, 1),
    (1, 4, 1),
    (1, 5, 1),
    (1, 6, 1),
    (2, 7, 1),
    (2, 8, 1),
    (3, 9, 1),
];

fn scaled(
    atoms: &[(&'static str, [f64; 3])],
    factor: f64,
    shift: f64,
) -> Vec<(&'static str, [f64; 3])> {
    atoms
        .iter()
        .map(|(s, p)| (*s, p.map(|x| ((x * factor + shift) * 1e4).round() / 1e4)))
        .collect()
}

fn forces_field(n: usize, scale: f64) -> String {
    let rows: Vec<String> = (0..n)
        .map(|i| format!("[{:.8e},{:.8e},{:.8e}]", scale * i as f64, -scale, 0.5))
        .collect();
    format!("[{}]", rows.join(",\n "))
}

fn sdf_record(block: &str, forces: &str, usage: &str, smiles: &str) -> String {
    format!("{block}>  <forces>  (1) \n{forces}\n\n>  <usage_flag>  (1) \n{usage}\n\n>  <SMILES>  (1) \n{smiles}\n\n$$$$\n")
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn charge_sum(record: &Value, key: &str) -> f64 {
    record[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| q.as_f64().unwrap())
        .sum()
}

#[test]
fn riniker_records_keep_nm_coordinates_and_forces() {
    let data = data_dir("riniker");
    // Ethanol twice (train), acetic acid once (test), a silane Ash cannot
    // charge (train) and a malformed record. Coordinates are written in nm.
    let ethanol_a = scaled(&ETHANOL, 0.1, 1.0);
    let ethanol_b = scaled(&ETHANOL, 0.1, 2.5);
    let acetic = [
        ("C", [0.0, 0.0, 0.0]),
        ("C", [0.15, 0.0, 0.0]),
        ("O", [0.21, 0.105, 0.0]),
        ("O", [0.215, -0.117, 0.0]),
        ("H", [-0.036, 0.102, 0.0]),
        ("H", [-0.036, -0.051, 0.088]),
        ("H", [-0.036, -0.051, -0.088]),
        ("H", [0.311, -0.105, 0.0]),
    ];
    let acetic_bonds = [
        (1, 2, 1),
        (2, 3, 2),
        (2, 4, 1),
        (1, 5, 1),
        (1, 6, 1),
        (1, 7, 1),
        (4, 8, 1),
    ];
    let silane = [
        ("Si", [0.0, 0.0, 0.0]),
        ("H", [0.148, 0.0, 0.0]),
        ("H", [-0.049, 0.14, 0.0]),
        ("H", [-0.049, -0.07, 0.121]),
        ("H", [-0.049, -0.07, -0.121]),
    ];
    let silane_bonds = [(1, 2, 1), (1, 3, 1), (1, 4, 1), (1, 5, 1)];
    let mut sdf = String::new();
    sdf.push_str(&sdf_record(
        &molfile(&ethanol_a, &ETHANOL_BONDS, &[]),
        &forces_field(9, 10.0),
        "train",
        "CCO",
    ));
    sdf.push_str(&sdf_record(
        &molfile(&acetic, &acetic_bonds, &[]),
        &forces_field(8, 3.0),
        "test",
        "CC(=O)O",
    ));
    sdf.push_str(&sdf_record(
        &molfile(&silane, &silane_bonds, &[]),
        &forces_field(5, 1.0),
        "train",
        "[SiH4]",
    ));
    sdf.push_str("garbage\nthat is not a molfile\n$$$$\n");
    sdf.push_str(&sdf_record(
        &molfile(&ethanol_b, &ETHANOL_BONDS, &[]),
        &forces_field(9, 20.0),
        "train",
        "CCO",
    ));
    write_gz(&data.join("raw/riniker2024/dataset.sdf.gz"), &sdf);

    let (header, records, report) = prepare(&data, "riniker-train", &["--limit", "10"]);
    assert_eq!(header["format"], "alpb-ff/prepared");
    assert_eq!(header["version"], 2);
    assert_eq!(header["dataset"], "riniker-train");
    assert_eq!(header["units"]["coords"], "nm");
    assert_eq!(records.len(), 1, "silane is skipped: {report:#}");
    let ethanol = &records[0];
    assert_eq!(ethanol["id"], "riniker-000000");
    assert_eq!(ethanol["dataset"], "riniker-train");
    assert_eq!(ethanol["smiles"], "CCO");
    assert_eq!(
        ethanol["elements"],
        serde_json::json!([6, 6, 8, 1, 1, 1, 1, 1, 1])
    );
    assert_eq!(ethanol["formal_charges"].as_array().unwrap().len(), 9);
    assert_eq!(ethanol["bonds"][0], serde_json::json!([0, 1, 1, false]));
    assert!(close(charge_sum(ethanol, "charges_ash"), 0.0, 1e-4));
    // Both records, coordinates exactly as written (nm, not scaled).
    let conformers = ethanol["conformers"].as_array().unwrap();
    assert_eq!(conformers.len(), 2);
    assert_eq!(conformers[0]["source"]["record"], 1);
    assert_eq!(conformers[1]["source"]["record"], 5);
    assert!(close(
        conformers[0]["coords"][0][0].as_f64().unwrap(),
        ethanol_a[0].1[0],
        1e-12
    ));
    assert!(close(
        conformers[1]["coords"][2][1].as_f64().unwrap(),
        ethanol_b[2].1[1],
        1e-12
    ));
    assert!(close(
        conformers[1]["target"]["mean_force"][3][0]
            .as_f64()
            .unwrap(),
        60.0,
        1e-9
    ));
    assert!(close(
        conformers[1]["target"]["mean_force"][3][1]
            .as_f64()
            .unwrap(),
        -20.0,
        1e-9
    ));
    assert_eq!(report["molecules_written"], 1);
    assert_eq!(
        report["molecules_skipped"]["counts"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_u64().unwrap())
            .sum::<u64>(),
        1
    );
    assert!(data.join("prepared/riniker-index.json.gz").exists());

    // The test split reuses the index.
    let (header, records, report) = prepare(&data, "riniker-test", &[]);
    assert_eq!(header["dataset"], "riniker-test");
    assert_eq!(records.len(), 1, "{report:#}");
    let acetic_record = &records[0];
    assert_eq!(acetic_record["smiles"], "CC(=O)O");
    assert!(acetic_record["bonds"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!([1, 2, 2, false])));
    assert_eq!(acetic_record["conformers"][0]["source"]["record"], 2);
    assert!(close(
        acetic_record["conformers"][0]["coords"][3][1]
            .as_f64()
            .unwrap(),
        -0.117,
        1e-12
    ));
}

#[test]
fn freesolv_records_fix_nitro_groups_and_convert_units() {
    let data = data_dir("freesolv");
    let root = data.join("raw/freesolv/repo");
    write(
        &root.join("database.json"),
        r#"{"mobley_2": {"smiles": "C[N+](=O)[O-]", "iupac": "nitromethane", "expt": -4.0, "d_expt": 0.6},
            "mobley_1": {"smiles": "CCO", "iupac": "ethanol", "expt": -5.0, "d_expt": 0.2}}"#,
    );
    write(
        &root.join("sdffiles/mobley_1.sdf"),
        &format!("mobley_1{}$$$$\n", molfile(&ETHANOL, &ETHANOL_BONDS, &[])),
    );
    let nitromethane = [
        ("C", [0.0, 0.0, 0.0]),
        ("N", [1.49, 0.0, 0.0]),
        ("O", [2.09, 1.07, 0.0]),
        ("O", [2.09, -1.07, 0.0]),
        ("H", [-0.35, 1.03, 0.0]),
        ("H", [-0.35, -0.51, 0.89]),
        ("H", [-0.35, -0.51, -0.89]),
    ];
    write(
        &root.join("sdffiles/mobley_2.sdf"),
        &format!(
            "mobley_2{}$$$$\n",
            molfile(
                &nitromethane,
                &[
                    (1, 2, 1),
                    (2, 3, 1),
                    (2, 4, 1),
                    (1, 5, 1),
                    (1, 6, 1),
                    (1, 7, 1)
                ],
                &[(3, -1), (4, -1)]
            )
        ),
    );
    let (header, records, report) = prepare(&data, "freesolv", &[]);
    assert_eq!(header["dataset"], "freesolv");
    assert_eq!(records.len(), 2, "{report:#}");
    let ethanol = &records[0];
    assert_eq!(ethanol["id"], "mobley_1");
    assert!(close(
        ethanol["conformers"][0]["coords"][0][0].as_f64().unwrap(),
        0.11879,
        1e-12
    ));
    assert!(close(
        ethanol["targets"]["dg_exp"].as_f64().unwrap(),
        -5.0 * 4.184,
        1e-12
    ));
    assert!(close(
        ethanol["targets"]["dg_exp_unc"].as_f64().unwrap(),
        0.2 * 4.184,
        1e-12
    ));
    let nitro = &records[1];
    assert_eq!(nitro["id"], "mobley_2");
    assert_eq!(
        nitro["formal_charges"],
        serde_json::json!([0, 1, 0, -1, 0, 0, 0])
    );
    assert!(nitro["bonds"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!([1, 2, 2, false])));
    assert!(close(charge_sum(nitro, "charges_ash"), 0.0, 1e-4));
    assert_eq!(report["details"]["nitro_fix"]["molecules"], 1);
}

#[test]
fn flexisol_conformers_follow_the_smiles_atom_order() {
    let data = data_dir("flexisol");
    let root = data.join("raw/flexisol/repo");
    write(
        &root.join("data/references/dgsolv-references.csv"),
        "FlexiSol Name,IUPAC Name,Solvent,SMILES,Value (\\kcalpmole),Ref.\n\
         ethanol,\"ethanol, absolute\",water,CCO,-5.0,ref\n\
         ethanol,ethanol,octanol,CCO,-4.0,ref\n",
    );
    // The XYZ order differs from the SMILES order (C, C, O, H...).
    let order = [8, 2, 6, 1, 7, 0, 3, 4, 5];
    let xyz = |shift: f64| {
        let mut text = String::from("9\nCONF\n");
        for &i in &order {
            let (symbol, p) = ETHANOL[i];
            text.push_str(&format!(
                "{symbol} {:.4} {:.4} {:.4}\n",
                p[0] + shift,
                p[1],
                p[2]
            ));
        }
        text
    };
    for (phase, k, shift) in [("solv", 0, 0.0), ("solv", 1, 1.0), ("gas", 0, 2.0)] {
        write(
            &root.join(format!(
                "flexisol/{phase}/water/ethanol_chrg0_t0_c{k}/coord.xyz"
            )),
            &xyz(shift),
        );
    }
    // A broken conformer (O-H bond stretched to 3 A) is skipped alone.
    let broken = xyz(0.0).replace("H -1.9450 0.3561", "H -4.1000 0.3561");
    write(
        &root.join("flexisol/solv/water/ethanol_chrg0_t0_c2/coord.xyz"),
        &broken,
    );
    write(
        &root.join("data/raw_energies/energies.csv"),
        "path,structuremode,solvent,charge,tautomer,conformer,name,el_r2scan-3c,alpb\n\
         flexisol/solv/water/ethanol_chrg0_t0_c0,solv,water,0,0,0,ethanol,-155.0,-0.008\n\
         flexisol/gas/water/ethanol_chrg0_t0_c0,gas,water,0,0,0,ethanol,-155.1,-0.007\n",
    );

    let (header, records, report) = prepare(&data, "flexisol", &[]);
    assert_eq!(header["dataset"], "flexisol");
    assert_eq!(records.len(), 1, "{report:#}");
    let ethanol = &records[0];
    assert_eq!(ethanol["id"], "flexisol:ethanol");
    assert_eq!(
        ethanol["elements"],
        serde_json::json!([6, 6, 8, 1, 1, 1, 1, 1, 1])
    );
    assert!(close(
        ethanol["targets"]["dg_exp"].as_f64().unwrap(),
        -5.0 * 4.184,
        1e-12
    ));
    let conformers = ethanol["conformers"].as_array().unwrap();
    assert_eq!(conformers.len(), 3);
    let first = &conformers[0];
    assert_eq!(first["source"]["phase"], "solv");
    assert_eq!(
        first["source"]["path"],
        "raw/flexisol/repo/flexisol/solv/water/ethanol_chrg0_t0_c0/coord.xyz"
    );
    assert!(close(
        first["source"]["el_r2scan_3c"].as_f64().unwrap(),
        -155.0 * 2625.4996394799,
        1e-6
    ));
    // SMILES atom 0 is the methyl carbon, atom 2 the oxygen; nm.
    assert!(close(
        first["coords"][0][0].as_f64().unwrap(),
        0.11879,
        1e-12
    ));
    assert!(close(
        first["coords"][2][0].as_f64().unwrap(),
        -0.11867,
        1e-12
    ));
    assert!(close(
        conformers[1]["coords"][0][0].as_f64().unwrap(),
        0.21879,
        1e-12
    ));
    assert_eq!(conformers[2]["source"]["phase"], "gas");
    assert!(conformers[1]["source"].get("el_r2scan_3c").is_none());
    assert_eq!(
        report["conformers_skipped"]["counts"]
            .as_object()
            .unwrap()
            .len(),
        1
    );
}

/// RT ln 10 and RT ln 24.46 at 298.15 K, kcal/mol.
fn proton_terms() -> (f64, f64) {
    let rt = 0.001_987_204_3 * 298.15;
    (rt * 10f64.ln(), rt * 24.46f64.ln())
}

/// The ion value an anion cycle gives with dG_solv(H+) = `p`.
fn anion_dg(p: f64, pka: f64, gas: f64, neutral: f64) -> f64 {
    let (ln10, standard) = proton_terms();
    ln10 * pka - gas - standard + neutral - p
}

/// The ion value a cation cycle gives with dG_solv(H+) = `p`.
fn cation_dg(p: f64, pka: f64, gas: f64, neutral: f64) -> f64 {
    let (ln10, standard) = proton_terms();
    p + neutral + gas + standard - ln10 * pka
}

const ACETATE_XYZ: &str = "7\n-1 1\nO 2.15 1.08 0.0\nH -0.36 1.03 0.0\nC 1.52 0.0 0.0\nH -0.36 -0.51 0.89\nC 0.0 0.0 0.0\nO 2.15 -1.08 0.0\nH -0.36 -0.51 -0.89\n";
const METHYLAMMONIUM_XYZ: &str = "8\n1 1\nC 0.0 0.0 0.0\nN 1.49 0.0 0.0\nH -0.36 1.03 0.0\nH -0.36 -0.51 0.89\nH -0.36 -0.51 -0.89\nH 1.85 0.97 0.0\nH 1.85 -0.48 0.84\nH 1.85 -0.48 -0.84\n";
const ETHYLAMMONIUM_XYZ: &str = "11\n\nC 0.0 0.0 0.0\nC 1.52 0.0 0.0\nN 2.05 1.40 0.0\nH -0.36 1.03 0.0\nH -0.36 -0.51 0.89\nH -0.36 -0.51 -0.89\nH 1.88 -0.52 0.89\nH 1.88 -0.52 -0.89\nH 3.08 1.40 0.0\nH 1.70 1.88 0.84\nH 1.70 1.88 -0.84\n";
const METHOXIDE_XYZ: &str = "5\nCoordinates\n  C 0.0 0.0 0.0\n  O 1.35 0.0 0.0\n  H -0.36 1.03 0.0\n  H -0.36 -0.51 0.89\n  H -0.36 -0.51 -0.89\n";

#[test]
fn ions_share_one_proton_scale_and_are_written_once() {
    let data = data_dir("ions");
    // IonSolv-Aq on its own scale, -265.9 kcal/mol.
    let p_ionsolv = -265.9;
    let ionsolv = format!(
        "id,smiles,dGsolv,dGsolv_error,gas_acidity,gas_acidity_error,gas_acidity_source,dG_neutral,dG_neutral_error,pKa,pKa_error,pKa_source,dG_proton_error,charge,ion_functional_group,InChI_fixedH\n\
         c0,C[NH3+],{},2.4,214.0,2.0,nist,-4.5,0.0,10.6,0.1,iupac_pka,0.4,cation,aminium,\"InChI=1/a,b\"\n\
         a0,CC(=O)[O-],{},2.5,341.0,2.0,nist,-6.7,0.0,4.8,0.1,iupac_pka,0.4,anion,carboxylate,\"InChI=1/c\"\n",
        cation_dg(p_ionsolv, 10.6, 214.0, -4.5),
        anion_dg(p_ionsolv, 4.8, 341.0, -6.7),
    );
    let root = data.join("raw/ionsolv_aq");
    write(&root.join("archive/ionsolv_v1a.csv"), &ionsolv);
    let sets = root.join("xyzs/xyzs/ionsolv_aq");
    // c0: the SMD-water conformers are another molecule, SMD gas c3 maps.
    write(&sets.join("smd_solvent/c0_c0.xyz"), ACETATE_XYZ);
    write(&sets.join("smd_solvent/c0_c10.xyz"), ACETATE_XYZ);
    write(&sets.join("smd_gas/c0_c3.xyz"), METHYLAMMONIUM_XYZ);
    write(&sets.join("smd_solvent/a0_c0.xyz"), ACETATE_XYZ);
    write(&sets.join("cosmors/a0_c0.xyz"), ACETATE_XYZ);

    // DISSOLVE on -262.75 kcal/mol, latin-1 with CRLF line ends.
    let p_dissolve = -262.75;
    let line = |cells: [String; 8], references: &str| {
        let [number, name, charge, smiles, water, gas, neutral, pka] = cells;
        format!("{number},{name},{charge},X,N,{smiles},{water},,,,1,,,,{gas},{neutral},,,,53,{pka},,,,50,,,,{references}\r\n")
    };
    let mut dissolve = String::from("Number,IUPAC-Name,Charge,Molecular Formula,SMILES neutral,SMILES Ion,Water,DMSO,MeCN,MeOH,Water,DMSO,MeCN,MeOH,dG_gas,Water_neutral,DMSO_neutral,MeCN_neutral,MeOH_neutral,Water_neutral_ref,Water_pka,DMSO_pka,MeCN_pka,MeOH_pka,Water_pka_ref,DMSO_pka_ref,MeCN_pka_Ref,MeOH_pka_ref,References\r\n");
    let cells =
        |n: &str, name: &str, z: &str, smiles: &str, dg: f64, gas: f64, neutral: f64, pka: f64| {
            [
                n.to_owned(),
                name.to_owned(),
                z.to_owned(),
                smiles.to_owned(),
                dg.to_string(),
                gas.to_string(),
                neutral.to_string(),
                pka.to_string(),
            ]
        };
    dissolve.push_str(&line(
        cells(
            "1",
            "acetic acid",
            "-1",
            "CC(=O)[O-]",
            anion_dg(p_dissolve, 4.76, 341.5, -6.7),
            341.5,
            -6.7,
            4.76,
        ),
        "\"1. M\u{fc}ller, A.\"",
    ));
    dissolve.push_str(&line(
        cells(
            "2",
            "ethanamine",
            "1",
            "CC[NH3+]",
            cation_dg(p_dissolve, 10.7, 213.0, -4.5),
            213.0,
            -4.5,
            10.7,
        ),
        "",
    ));
    dissolve.push_str(&line(
        [
            "3".into(),
            "no water".into(),
            "1".into(),
            "C[NH3+]".into(),
            String::new(),
            "200".into(),
            "-4".into(),
            "10".into(),
        ],
        "",
    ));
    let bytes: Vec<u8> = dissolve
        .chars()
        .map(|c| u8::try_from(u32::from(c)).unwrap())
        .collect();
    let path = data.join("raw/dissolve/bag/10.22000-883/data/dataset/DISSOLVE.csv");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    let xyz = data.join("raw/dissolve/xyz/xyz_files/charged_molecules");
    write(&xyz.join("i1.xyz"), ACETATE_XYZ);
    write(&xyz.join("i2.xyz"), ETHYLAMMONIUM_XYZ);
    write(&xyz.join("i3.xyz"), METHYLAMMONIUM_XYZ);

    // DISSOLVE2-ANIONS on -254.3 kcal/mol; one DMSO row.
    let p_d2a = -254.3;
    let d2a = format!(
        "key,anion_smiles,reaction_smiles,solvent_smiles,dG_solv_ion,dG_solv_neutral,pKa,pKa_source,dG_gas,dG_solv_ion_cosmo\n\
         0,CC(=O)[O-],CC(=O)O>>CC(=O)[O-],CS(C)=O,-60.0,-8.0,12.0,ibond,348.0,-55.0\n\
         0,CC(=O)[O-],CC(=O)O>>CC(=O)[O-],O,{},-6.9,4.8,ibond,348.0,-75.0\n\
         5,C[O-],CO>>C[O-],O,{},-5.1,15.5,ibond,380.0,-90.0\n\
         6,C[Se-],C[SeH]>>C[Se-],O,{},-1.0,9.0,ibond,350.0,-70.0\n",
        anion_dg(p_d2a, 4.8, 348.0, -6.9),
        anion_dg(p_d2a, 15.5, 380.0, -5.1),
        anion_dg(p_d2a, 9.0, 350.0, -1.0),
    );
    let root = data.join("raw/anion2025/data/data");
    write(&root.join("DISSOLVE2-ANIONS.csv"), &d2a);
    let xyz_info = serde_json::json!({
        "0": {"smiles": "CC(=O)O", "charged_sm": "CC(=O)[O-]", "xyz_neutral": "", "xyz_ion": ACETATE_XYZ},
        "5": {"smiles": "CO", "charged_sm": "C[O-]", "xyz_neutral": "", "xyz_ion": METHOXIDE_XYZ},
    });
    write(&root.join("xyz_info.json"), &xyz_info.to_string());

    let (header, records, report) = prepare(&data, "ions", &[]);
    assert_eq!(header["dataset"], "ions");
    let ids: Vec<&str> = records.iter().map(|r| r["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        ["ionsolv:c0", "ionsolv:a0", "dissolve:2", "d2a:5"],
        "{report:#}"
    );

    let scales = &report["details"]["proton_scale"]["sources"];
    for (source, p) in [
        ("ionsolv", p_ionsolv),
        ("dissolve", p_dissolve),
        ("d2a", p_d2a),
    ] {
        let fitted = scales[source]["p_kcal_per_mol"].as_f64().unwrap();
        assert!(close(fitted, p, 1e-9), "{source}: {fitted}");
    }
    // Every value on the -265.9 scale: the cation 3.15 and the anion 11.6
    // kcal/mol away from its source value.
    let dg = |record: &Value, key: &str| record["targets"][key].as_f64().unwrap();
    let ethylammonium = &records[2];
    assert!(close(
        dg(ethylammonium, "dg_exp"),
        cation_dg(p_ionsolv, 10.7, 213.0, -4.5) * 4.184,
        1e-9
    ));
    assert!(close(dg(ethylammonium, "dg_exp_unc"), 1.5 * 4.184, 1e-12));
    let methoxide = &records[3];
    assert!(close(
        dg(methoxide, "dg_exp"),
        anion_dg(p_ionsolv, 15.5, 380.0, -5.1) * 4.184,
        1e-9
    ));
    assert!(close(dg(methoxide, "dg_exp_unc"), 3.0 * 4.184, 1e-12));
    assert!(close(dg(&records[0], "dg_exp_unc"), 2.4 * 4.184, 1e-12));
    for record in &records {
        let formal: i64 = record["formal_charges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| q.as_i64().unwrap())
            .sum();
        assert_eq!(formal.abs(), 1);
        assert!(close(
            charge_sum(record, "charges_ash"),
            formal as f64,
            1e-6
        ));
    }

    // Geometry provenance: c0 falls back to SMD gas conformer 3.
    let source = &records[0]["conformers"][0]["source"];
    assert_eq!(
        source["path"],
        "raw/ionsolv_aq/xyzs/xyzs/ionsolv_aq/smd_gas/c0_c3.xyz"
    );
    assert_eq!(
        records[1]["conformers"][0]["source"]["path"],
        "raw/ionsolv_aq/xyzs/xyzs/ionsolv_aq/smd_solvent/a0_c0.xyz"
    );
    assert_eq!(
        records[2]["conformers"][0]["source"]["path"],
        "raw/dissolve/xyz/xyz_files/charged_molecules/i2.xyz"
    );
    assert_eq!(
        records[3]["conformers"][0]["source"]["path"],
        "raw/anion2025/data/data/xyz_info.json#5"
    );

    // Acetate is written once, from IonSolv-Aq.
    assert_eq!(report["molecules_considered"], 7);
    let skipped = &report["molecules_skipped"]["counts"];
    assert_eq!(skipped["duplicate of a higher-priority record"], 2);
    assert_eq!(skipped["element outside H C N O F P S Cl Br I"], 1);
    let duplicates = &report["details"]["duplicates"];
    assert_eq!(duplicates["dropped"][0]["dropped"], "dissolve:1");
    assert_eq!(duplicates["dropped"][1]["kept"], "ionsolv:a0");
    assert_eq!(duplicates["pairs"]["ionsolv/d2a"]["pairs"], 1);
    let sources = &report["details"]["sources"];
    assert_eq!(sources["dissolve"]["not_aqueous_ion_rows"], 1);
    assert_eq!(sources["d2a"]["not_aqueous_ion_rows"], 1);
    assert_eq!(sources["ionsolv"]["geometry_not_first_candidate"], 1);
    assert_eq!(report["details"]["written_cations"], 2);
}
