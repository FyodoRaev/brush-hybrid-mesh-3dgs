#![recursion_limit = "256"]

// Headless trainer binary.
fn main() -> anyhow::Result<()> {
    use brush_cli::{Cli, build_process, run_headless};
    use clap::Parser;

    let args = Cli::parse().validate()?;

    let process = build_process(&args);

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Failed to initialize tokio runtime")
        .block_on(run_headless(process, args.train_stream))
}
