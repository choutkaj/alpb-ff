//! Katzberger & Riniker 2024 mean solvent forces (`dataset.sdf.gz`).
//!
//! The gzipped SDF (4.6 GB) is streamed twice: once to index the records by
//! SMILES (cached in `prepared/riniker-index.json.gz`), once to collect the
//! records of the selected molecules. Molfile coordinates are in **nm** in
//! this file, although molfiles are normally in angstroms: they are read as
//! written and never scaled.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::mpsc;

use flate2::read::{GzDecoder, MultiGzDecoder};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::chem::{self, Charger, ConnectionTable};
use super::output::{
    Conformer, ConformerSource, ConformerTarget, Molecule, Report, Skips, Targets, Writer,
};
use super::{sample_indices, Dataset, Options, Skip};

/// The SDF, relative to the data directory.
const SDF: &str = "raw/riniker2024/dataset.sdf.gz";
/// The record index, relative to the data directory.
const INDEX: &str = "prepared/riniker-index.json.gz";

/// Molecules processed per parallel batch.
const BATCH: usize = 256;

// ---------------------------------------------------------------- framing

/// Streams the records of an SDF: the text of each record up to, and
/// excluding, its `$$$$` line, with its 1-based record number.
pub(crate) struct RecordReader<R> {
    reader: R,
    line: Vec<u8>,
    record: Vec<u8>,
    number: u64,
    done: bool,
}

impl<R: BufRead> RecordReader<R> {
    pub(crate) fn new(reader: R) -> Self {
        Self {
            reader,
            line: Vec::with_capacity(256),
            record: Vec::with_capacity(1 << 16),
            number: 0,
            done: false,
        }
    }

    fn emit(&mut self) -> Option<std::io::Result<(u64, String)>> {
        if self.record.iter().all(u8::is_ascii_whitespace) {
            self.record.clear();
            return None;
        }
        self.number += 1;
        let text = match String::from_utf8(std::mem::take(&mut self.record)) {
            Ok(text) => text,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        };
        self.record = Vec::with_capacity(text.len().max(1 << 12));
        Some(Ok((self.number, text)))
    }
}

impl<R: BufRead> Iterator for RecordReader<R> {
    type Item = std::io::Result<(u64, String)>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            self.line.clear();
            match self.reader.read_until(b'\n', &mut self.line) {
                Ok(0) => {
                    self.done = true;
                    return self.emit();
                }
                Ok(_) => {
                    let trimmed = self.line.trim_ascii_end();
                    if trimmed == b"$$$$" {
                        if let Some(record) = self.emit() {
                            return Some(record);
                        }
                    } else {
                        self.record.extend_from_slice(&self.line);
                    }
                }
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
            }
        }
        None
    }
}

/// Opens a gzipped SDF for streaming.
fn open_sdf(
    path: &Path,
) -> Result<RecordReader<BufReader<MultiGzDecoder<BufReader<File>>>>, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let decoder = MultiGzDecoder::new(BufReader::with_capacity(1 << 20, file));
    Ok(RecordReader::new(BufReader::with_capacity(
        1 << 20,
        decoder,
    )))
}

/// The value of SD data field `name` in a raw record (its first line),
/// found without parsing the connection table.
pub(crate) fn tag<'a>(record: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("<{name}>");
    let mut search = record.len();
    while let Some(at) = record[..search].rfind(&needle) {
        let line_start = record[..at].rfind('\n').map_or(0, |i| i + 1);
        if record[line_start..].starts_with('>') {
            let value_start = record[at..].find('\n')? + at + 1;
            let value_end = record[value_start..]
                .find('\n')
                .map_or(record.len(), |i| value_start + i);
            return Some(record[value_start..value_end].trim());
        }
        search = at;
    }
    None
}

// ------------------------------------------------------------------ index

/// The record index of `dataset.sdf.gz` (`prepared/riniker-index.json.gz`).
#[derive(Debug, Serialize, Deserialize)]
struct Index {
    format: String,
    source_bytes: u64,
    molecules: Vec<IndexEntry>,
}

/// One molecule (distinct `SMILES` tag) of the index, in order of first
/// appearance; its position is the molecule id `riniker-<position>`.
#[derive(Debug, Serialize, Deserialize)]
struct IndexEntry {
    smiles: String,
    train_records: usize,
    test_records: usize,
}

const INDEX_FORMAT: &str = "alpb-ff/riniker-index";

fn molecule_id(position: usize) -> String {
    format!("riniker-{position:06}")
}

/// Indexes the molecules by streaming the SDF once.
fn index_molecules(path: &Path) -> Result<Vec<IndexEntry>, String> {
    let mut positions: HashMap<String, usize> = HashMap::new();
    let mut molecules: Vec<IndexEntry> = Vec::new();
    for item in open_sdf(path)? {
        let (number, record) = item.map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        if number % 500_000 == 0 {
            eprintln!("  indexed {number} records, {} molecules", molecules.len());
        }
        let Some(smiles) = tag(&record, "SMILES") else {
            continue;
        };
        let position = *positions.entry(smiles.to_owned()).or_insert_with(|| {
            molecules.push(IndexEntry {
                smiles: smiles.to_owned(),
                train_records: 0,
                test_records: 0,
            });
            molecules.len() - 1
        });
        match tag(&record, "usage_flag") {
            Some("train") => molecules[position].train_records += 1,
            Some("test") => molecules[position].test_records += 1,
            _ => {}
        }
    }
    Ok(molecules)
}

/// Loads the cached index if it matches the SDF's size, else builds and
/// caches it.
fn load_or_build_index(options: &Options) -> Result<Index, String> {
    let sdf = options.data_path(SDF);
    let path = options.data_path(INDEX);
    let bytes = std::fs::metadata(&sdf)
        .map_err(|e| format!("Cannot stat {}: {e}", sdf.display()))?
        .len();
    if let Ok(file) = File::open(&path) {
        let reader = BufReader::new(GzDecoder::new(BufReader::new(file)));
        match serde_json::from_reader::<_, Index>(reader) {
            Ok(index) if index.format == INDEX_FORMAT && index.source_bytes == bytes => {
                eprintln!("  using the record index {}", path.display());
                return Ok(index);
            }
            _ => eprintln!("  the record index {} is stale; rebuilding", path.display()),
        }
    }
    eprintln!("  indexing {} (one full pass)", sdf.display());
    let index = Index {
        format: INDEX_FORMAT.to_owned(),
        source_bytes: bytes,
        molecules: index_molecules(&sdf)?,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    let partial = path.with_extension("gz.part");
    let file =
        File::create(&partial).map_err(|e| format!("Cannot create {}: {e}", partial.display()))?;
    let mut encoder =
        flate2::write::GzEncoder::new(std::io::BufWriter::new(file), flate2::Compression::new(6));
    serde_json::to_writer(&mut encoder, &index)
        .map_err(|e| format!("Cannot write {}: {e}", partial.display()))?;
    encoder
        .finish()
        .map_err(|e| format!("Cannot write {}: {e}", partial.display()))?;
    std::fs::rename(&partial, &path)
        .map_err(|e| format!("Cannot rename {}: {e}", partial.display()))?;
    Ok(index)
}

// ------------------------------------------------------------- processing

/// Collected records of one selected molecule.
struct Group {
    position: usize,
    records: Vec<(u64, String)>,
}

/// One parsed SDF record.
struct ParsedRecord {
    table: ConnectionTable,
    /// Coordinates as written (nm in this file).
    coords: Vec<[f64; 3]>,
    /// The `forces` field, kJ/mol/nm.
    forces: Vec<[f64; 3]>,
}

/// Parses raw record `number`.
fn parse_record(number: u64, text: &str) -> Result<ParsedRecord, Skip> {
    let newline = if text.ends_with('\n') { "" } else { "\n" };
    let document = kekule::sdf::parse_str(&format!("{text}{newline}$$$$\n"), Default::default())
        .map_err(|e| Skip::new("sdf: parse", e.to_string()))?;
    let record = document
        .records()
        .first()
        .ok_or_else(|| Skip::new("sdf: parse", "The record is empty."))?;
    let table = ConnectionTable::from_molfile(record.molfile())?;
    let coords = chem::raw_positions(record.molfile());
    let forces = record
        .data_fields()
        .iter()
        .find(|f| f.name() == "forces")
        .ok_or_else(|| {
            Skip::new(
                "sdf: forces field",
                format!("Record {number} has no forces."),
            )
        })?;
    let forces = parse_forces(forces.value(), table.atom_count())?;
    Ok(ParsedRecord {
        table,
        coords,
        forces,
    })
}

/// Parses a Python-like nested list of N x 3 finite numbers.
pub(crate) fn parse_forces(text: &str, atoms: usize) -> Result<Vec<[f64; 3]>, Skip> {
    let mut values = Vec::with_capacity(3 * atoms);
    for token in text
        .split(|c: char| c == '[' || c == ']' || c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
    {
        let value = token.parse().ok().filter(|v: &f64| v.is_finite());
        values.push(value.ok_or_else(|| {
            Skip::new(
                "sdf: forces field",
                format!("The forces field has {token:?}, not a finite number."),
            )
        })?);
    }
    if values.len() != 3 * atoms {
        return Err(Skip::new(
            "sdf: forces field",
            format!(
                "The forces field has {} numbers for {atoms} atoms.",
                values.len()
            ),
        ));
    }
    Ok(values.as_chunks::<3>().0.to_vec())
}

/// Builds the prepared molecule of one group of records.
fn process(
    options: &Options,
    charger: &Charger,
    smiles: &str,
    group: &Group,
    conformer_skips: &mut Vec<Skip>,
) -> Result<Molecule, Skip> {
    let id = molecule_id(group.position);
    let mut reference: Option<ConnectionTable> = None;
    let mut conformers = Vec::new();
    for (number, text) in &group.records {
        let ParsedRecord {
            table,
            coords,
            forces,
        } = match parse_record(*number, text) {
            Ok(parsed) => parsed,
            Err(skip) => {
                conformer_skips.push(skip);
                continue;
            }
        };
        if *reference.get_or_insert_with(|| table.clone()) != table {
            conformer_skips.push(Skip::new(
                "record: topology differs from the molecule's first record",
                format!("Record {number} of {id} has a different connection table."),
            ));
            continue;
        }
        conformers.push(Conformer {
            coords,
            target: Some(ConformerTarget { mean_force: forces }),
            source: ConformerSource {
                record: Some(*number),
                ..Default::default()
            },
        });
    }
    let table = reference.ok_or_else(|| {
        Skip::new(
            "no usable record",
            format!("No record of {id} could be read."),
        )
    })?;
    let (molecule, topology) = table.perceived()?;
    let (charges_ash, charges_ash_source) = charger.charges(&molecule)?;
    let mut notes = Vec::new();
    if conformers.len() != group.records.len() {
        notes.push(format!(
            "{} of {} records kept",
            conformers.len(),
            group.records.len()
        ));
    }
    let molecule = Molecule {
        id,
        dataset: options.dataset.name(),
        smiles: smiles.to_owned(),
        name: None,
        elements: topology.elements,
        formal_charges: topology.formal_charges,
        bonds: topology.bonds,
        charges_ash,
        charges_ash_source,
        conformers,
        targets: Targets::default(),
        notes,
    };
    molecule.validate()?;
    Ok(molecule)
}

// ------------------------------------------------------------------ run

/// Prepares `riniker-train` or `riniker-test`.
pub(crate) fn prepare(options: &Options) -> Result<Report, String> {
    let train = options.dataset == Dataset::RinikerTrain;
    let usage = if train { "train" } else { "test" };
    let index = load_or_build_index(options)?;
    // Molecules with records of both kinds belong to the test set.
    let expected_records = |m: &IndexEntry| match (train, m.test_records) {
        (true, 0) => m.train_records,
        (true, _) => 0,
        (false, records) => records,
    };
    let candidates: Vec<usize> = (0..index.molecules.len())
        .filter(|&position| expected_records(&index.molecules[position]) > 0)
        .collect();
    let mut expected: HashMap<String, (usize, usize)> = HashMap::new();
    for i in sample_indices(candidates.len(), options.limit) {
        let position = candidates[i];
        let entry = &index.molecules[position];
        expected.insert(entry.smiles.clone(), (position, expected_records(entry)));
    }
    let selected = expected.len();
    eprintln!(
        "  {} {usage} molecules in the index, {selected} selected",
        candidates.len()
    );
    let charger = Charger::ash()?;
    let mut writer = Writer::create(options, &charger, SDF)?;

    // Reader thread: frame records, keep those of the selected molecules and
    // send each molecule once all its records have arrived.
    let sdf_path = options.data_path(SDF);
    let (sender, receiver) = mpsc::sync_channel::<Group>(4 * BATCH);
    let reader = std::thread::spawn(move || -> Result<(u64, usize), String> {
        let mut pending: HashMap<usize, Vec<(u64, String)>> = HashMap::new();
        let mut total = 0;
        for item in open_sdf(&sdf_path)? {
            let (number, record) =
                item.map_err(|e| format!("Cannot read {}: {e}", sdf_path.display()))?;
            total = number;
            let Some(&(position, count)) = tag(&record, "SMILES").and_then(|s| expected.get(s))
            else {
                continue;
            };
            if tag(&record, "usage_flag") != Some(usage) {
                continue;
            }
            let records = pending.entry(position).or_default();
            records.push((number, record));
            if records.len() >= count {
                let records = pending.remove(&position).unwrap_or_default();
                if sender.send(Group { position, records }).is_err() {
                    break; // The writer failed and reports why.
                }
            }
        }
        Ok((total, pending.len()))
    });

    let mut skips = Skips::default();
    let mut conformer_skips = Skips::default();
    let mut considered = 0;
    loop {
        let batch: Vec<Group> = receiver.iter().take(BATCH).collect();
        if batch.is_empty() {
            break;
        }
        considered += batch.len();
        let results: Vec<_> = batch
            .par_iter()
            .map(|group| {
                let smiles = &index.molecules[group.position].smiles;
                let mut local = Vec::new();
                let result = process(options, &charger, smiles, group, &mut local);
                (group.position, result, local)
            })
            .collect();
        for (position, result, local) in results {
            for skip in &local {
                conformer_skips.add(skip);
            }
            match result {
                Ok(molecule) => writer.molecule(&molecule)?,
                Err(skip) => skips.add_named(&molecule_id(position), &skip),
            }
        }
        if considered % (8 * BATCH) == 0 {
            eprintln!("  processed {considered} molecules");
        }
    }
    let (records, incomplete) = reader
        .join()
        .map_err(|_| "The SDF reader thread panicked.".to_owned())??;
    if incomplete > 0 {
        return Err(format!(
            "{incomplete} molecules have fewer records in the SDF than in the index. Delete {INDEX} to rebuild it."
        ));
    }
    writer.finish(
        considered,
        skips,
        conformer_skips,
        serde_json::json!({
            "sdf_records": records,
            "index_molecules": index.molecules.len(),
            "candidates": candidates.len(),
            "selected": selected,
        }),
    )
}
