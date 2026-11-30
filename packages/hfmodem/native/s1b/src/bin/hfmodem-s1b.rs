// SPDX-License-Identifier: AGPL-3.0-only
// SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
//! `hfmodem-s1b --fixture <dir> --data <root> --campaign <file> --out <dir>
//! [--diagnostic] [--tie-break release|ready-fifo]` (S1b design §3.1): each of
//! the campaign's episodes of the fixture, paced on host time, then the
//! receipt and its streams in `--out`.
//!
//! Every receipt is development evidence, never an R16 verdict. The tie-break
//! defaults to S1's original release, gate (b)'s verdict until the operator
//! rules; `ready-fifo` runs the alternative.
//!
//! `hfmodem-s1b bounds --fixture <dir> --data <root> --out <dir>
//! [--unit-policy <id>] [--repeat <n>]` is the bootstrap (S1b design §8): S1's
//! request passes, each followed by the episode's ready-set trials, then
//! `bootstrap.json` and the development bounds that follow from it, for this
//! build, policy, host and the fixture's input class.

use std::{env, path::PathBuf, process::ExitCode};

use hfmodem_engine::p1::UnitPolicy;
use hfmodem_s1::{meter, model::TieBreak};
use hfmodem_s1b::runner::{self, BoundsOptions, Options};

#[global_allocator]
static ALLOCATOR: meter::Counting = meter::Counting;

fn value<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>, String> {
    match args.iter().position(|a| a == flag) {
        None => Ok(None),
        Some(i) => args
            .get(i + 1)
            .map(|v| Some(v.as_str()))
            .ok_or(format!("{flag} needs a value")),
    }
}

fn path(args: &[String], flag: &str) -> Result<PathBuf, String> {
    value(args, flag)?
        .map(PathBuf::from)
        .ok_or(format!("{flag} is required"))
}

const BOUNDS_FLAGS: [&str; 5] = ["--fixture", "--data", "--out", "--unit-policy", "--repeat"];

fn bounds_options(args: &[String]) -> Result<BoundsOptions, String> {
    // Every argument is one of the flags, once, and its value.
    let mut seen = Vec::new();
    for pair in args.chunks(2) {
        let flag = pair[0].as_str();
        if !BOUNDS_FLAGS.contains(&flag) {
            return Err(format!("unknown argument {flag}"));
        }
        if seen.contains(&flag) {
            return Err(format!("{flag} given twice"));
        }
        if pair.len() < 2 {
            return Err(format!("{flag} needs a value"));
        }
        seen.push(flag);
    }
    let policy = match value(args, "--unit-policy")? {
        None => UnitPolicy::FIXED[0],
        Some("unlimited") => return Err("an unlimited read has no k-step bound".into()),
        Some(id) => UnitPolicy::named(id).ok_or(format!("unknown --unit-policy {id}"))?,
    };
    Ok(BoundsOptions {
        fixture: path(args, "--fixture")?,
        data: path(args, "--data")?,
        out: path(args, "--out")?,
        policy,
        repeat: value(args, "--repeat")?
            .map_or(Ok(1), str::parse)
            .map_err(|_| "bad --repeat")?,
    })
}

fn options(args: &[String]) -> Result<Options, String> {
    let path = |flag: &str| path(args, flag);
    let tie = match args.iter().position(|a| a == "--tie-break") {
        None => TieBreak::Release,
        Some(i) => match args.get(i + 1).map(String::as_str) {
            Some("release") => TieBreak::Release,
            Some("ready-fifo") => TieBreak::ReadyFifo,
            other => return Err(format!("--tie-break {other:?}")),
        },
    };
    Ok(Options {
        fixture: path("--fixture")?,
        data: path("--data")?,
        campaign: path("--campaign")?,
        out: path("--out")?,
        diagnostic: args.iter().any(|a| a == "--diagnostic"),
        tie,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("bounds") {
        let o = bounds_options(&args[1..]);
        return match o.and_then(|o| runner::bootstrap(&o).map(|r| (o, r))) {
            Ok((o, (rows, class))) => {
                println!(
                    "{rows} bounds for {class} at {}. Development bounds for this host and build; not target bounds.",
                    o.policy.id
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("hfmodem-s1b bounds: {e}");
                ExitCode::from(2)
            }
        };
    }
    match options(&args).and_then(|o| runner::run(&o)) {
        Ok(receipt) => {
            println!("{}", receipt.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hfmodem-s1b: {e}");
            ExitCode::from(2)
        }
    }
}
