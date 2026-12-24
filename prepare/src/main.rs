//! `alpbff-prepare`: turns the downloaded datasets into prepared records
//! (`docs/DATA.md`, "Prepared records").
//!
//! ```text
//! alpbff-prepare <dataset> [--limit N] [--out PATH] [--data DIR] [--threads N]
//! ```
//!
//! Every molecule is read with kekule, perceived and charged with NAGL Ash.
//! Molecules that fail any step are skipped and counted by reason in the run
//! report.
#![forbid(unsafe_code)]

mod chem;
mod flexisol;
mod freesolv;
mod graph;
mod ions;
mod output;
mod riniker;
mod solprop;

use std::path::PathBuf;
use std::process::ExitCode;

/// A molecule or conformer that was left out, with a stable reason (used as
/// the report key) and a one-sentence detail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Skip {
    pub(crate) reason: String,
    pub(crate) detail: String,
}

impl Skip {
    pub(crate) fn new(reason: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
            detail: detail.into(),
        }
    }
}

/// The datasets `prepare` knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dataset {
    RinikerTrain,
    RinikerTest,
    FreeSolv,
    FlexiSol,
    Ions,
    SolProp,
}

impl Dataset {
    const ALL: [Dataset; 6] = [
        Dataset::RinikerTrain,
        Dataset::RinikerTest,
        Dataset::FreeSolv,
        Dataset::FlexiSol,
        Dataset::Ions,
        Dataset::SolProp,
    ];

    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|d| d.name() == name)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Dataset::RinikerTrain => "riniker-train",
            Dataset::RinikerTest => "riniker-test",
            Dataset::FreeSolv => "freesolv",
            Dataset::FlexiSol => "flexisol",
            Dataset::Ions => "ions",
            Dataset::SolProp => "solprop",
        }
    }

    /// Molecules kept when `--limit` is not given (`None`: all).
    fn default_limit(self) -> Option<usize> {
        match self {
            Dataset::RinikerTrain => Some(20_000),
            _ => None,
        }
    }
}

/// Parsed command line of `alpbff-prepare`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Options {
    pub(crate) dataset: Dataset,
    pub(crate) limit: Option<usize>,
    pub(crate) out: PathBuf,
    pub(crate) data: PathBuf,
    pub(crate) threads: Option<usize>,
}

impl Options {
    /// Parses `args` (after the program name). `data_env` is the value of
    /// `ALPBFF_DATA`, if set.
    pub(crate) fn parse(args: &[String], data_env: Option<String>) -> Result<Self, String> {
        let mut dataset = None;
        let mut limit = None;
        let mut out = None;
        let mut data = data_env.map(PathBuf::from);
        let mut threads = None;
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            let mut value = |name: &str| {
                iter.next()
                    .cloned()
                    .ok_or_else(|| format!("{name} needs a value."))
            };
            match arg.as_str() {
                "--limit" => {
                    let v = value("--limit")?;
                    limit = Some(
                        v.parse::<usize>()
                            .map_err(|_| format!("--limit {v:?} is not a count."))?,
                    );
                }
                "--out" => out = Some(PathBuf::from(value("--out")?)),
                "--data" => data = Some(PathBuf::from(value("--data")?)),
                "--threads" => {
                    let v = value("--threads")?;
                    threads = Some(
                        v.parse::<usize>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| format!("--threads {v:?} is not a positive count."))?,
                    );
                }
                other if other.starts_with('-') => {
                    return Err(format!("Unknown option {other:?}."))
                }
                other => {
                    if dataset.is_some() {
                        return Err(format!("Unexpected argument {other:?}."));
                    }
                    dataset = Some(Dataset::parse(other).ok_or_else(|| {
                        format!(
                            "Unknown dataset {other:?}; expected one of {}.",
                            dataset_names()
                        )
                    })?);
                }
            }
        }
        let dataset = dataset
            .ok_or_else(|| format!("No dataset given; expected one of {}.", dataset_names()))?;
        let data = data.ok_or("No data directory is set; set ALPBFF_DATA or pass --data DIR.")?;
        let out = out.unwrap_or_else(|| {
            data.join("prepared")
                .join(format!("{}.jsonl.gz", dataset.name()))
        });
        Ok(Self {
            dataset,
            limit: limit.or(dataset.default_limit()),
            out,
            data,
            threads,
        })
    }

    /// A path under the data directory.
    pub(crate) fn data_path(&self, relative: &str) -> PathBuf {
        self.data.join(relative)
    }
}

fn dataset_names() -> String {
    Dataset::ALL
        .iter()
        .map(|d| d.name())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Usage text of `alpbff-prepare`.
pub(crate) fn usage() -> String {
    format!(
        "usage: alpbff-prepare <dataset> [--limit N] [--out PATH] [--data DIR] [--threads N]\n\n\
         datasets: {}\n\
         --limit N    molecules to keep, a fixed random subset (default: 20000 for riniker-train, all otherwise)\n\
         --out PATH   output .jsonl.gz (default <data>/prepared/<dataset>.jsonl.gz); the report goes\n\
         \x20            next to it as <dataset>.report.json\n\
         --data DIR   data directory with the downloaded datasets (default $ALPBFF_DATA; one\n\
         \x20            of the two is required)\n\
         --threads N  worker threads (default: all cores)\n",
        dataset_names()
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "-h" | "--help" | "help"))
    {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }
    let options = match Options::parse(&args, std::env::var("ALPBFF_DATA").ok()) {
        Ok(options) => options,
        Err(message) => {
            eprint!("alpbff-prepare: {message}\n\n{}", usage());
            return ExitCode::from(2);
        }
    };
    match prepare(&options) {
        Ok(report) => {
            print_summary(&options, &report);
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("alpbff-prepare {}: {message}", options.dataset.name());
            ExitCode::FAILURE
        }
    }
}

/// Prepares one dataset and writes its records and report.
pub(crate) fn prepare(options: &Options) -> Result<output::Report, String> {
    let mut builder = rayon::ThreadPoolBuilder::new();
    if let Some(threads) = options.threads {
        builder = builder.num_threads(threads);
    }
    let pool = builder
        .build()
        .map_err(|e| format!("Cannot start the worker threads: {e}"))?;
    let report = pool.install(|| match options.dataset {
        Dataset::RinikerTrain | Dataset::RinikerTest => riniker::prepare(options),
        Dataset::FreeSolv => freesolv::prepare(options),
        Dataset::FlexiSol => flexisol::prepare(options),
        Dataset::Ions => ions::prepare(options),
        Dataset::SolProp => solprop::prepare(options),
    })?;
    output::write_report(&output::report_path(&options.out), &report)?;
    Ok(report)
}

fn print_summary(options: &Options, report: &output::Report) {
    eprintln!(
        "alpbff-prepare {}: {} molecules ({} conformers) written to {}",
        report.dataset,
        report.molecules_written,
        report.conformers_written,
        options.out.display()
    );
    eprintln!(
        "  considered {}, skipped {} molecules and {} conformers",
        report.molecules_considered,
        report.molecules_skipped.total(),
        report.conformers_skipped.total()
    );
    for (reason, count) in &report.molecules_skipped.counts {
        eprintln!("  skipped molecule: {reason}: {count}");
    }
    for (reason, count) in &report.conformers_skipped.counts {
        eprintln!("  skipped conformer: {reason}: {count}");
    }
}

/// SplitMix64, a small deterministic generator.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` (`n > 0`), by rejection.
    fn below(&mut self, n: u64) -> u64 {
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % n;
            }
        }
    }
}

/// Indices of a random subset of `0..n` of size `limit` (all when `limit` is
/// `None` or at least `n`), in increasing order and the same in every run.
pub(crate) fn sample_indices(n: usize, limit: Option<usize>) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..n).collect();
    let Some(limit) = limit.filter(|&l| l < n) else {
        return indices;
    };
    let mut rng = SplitMix64(0);
    for i in 0..limit {
        let j = i + rng.below((n - i) as u64) as usize;
        indices.swap(i, j);
    }
    indices.truncate(limit);
    indices.sort_unstable();
    indices
}

#[cfg(test)]
mod tests;
