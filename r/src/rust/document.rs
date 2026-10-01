fn main() -> Result<(), Box<dyn std::error::Error>> {
    let wrapper_path = "../R/extendr-wrappers.R";
    let header = "#' @usage NULL\n#' @useDynLib popfidelity, .registration = TRUE\nNULL\n\n";
    let wrappers = popfidelityr::get_popfidelity_metadata()
        .make_r_wrappers(true, "popfidelity")
        .map_err(|error| format!("failed to generate wrappers: {error}"))?;
    std::fs::write(wrapper_path, format!("{header}{wrappers}"))
        .map_err(|error| format!("failed to write {wrapper_path}: {error}"))?;
    Ok(())
}
