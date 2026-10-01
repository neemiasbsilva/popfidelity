read_yaml_spec <- function(path) {
  keep_text <- function(value) value
  yaml::read_yaml(
    path,
    handlers = list(
      int = keep_text,
      float = keep_text,
      "float#fix" = keep_text,
      "float#exp" = keep_text
    )
  )
}

yaml_text <- function(value) {
  if (is.logical(value) && length(value) == 1L && !is.na(value)) {
    return(if (value) "True" else "False")
  }
  as.character(value)
}

parse_option <- function(raw, index, style) {
  if (!is.list(raw)) {
    raw <- list(label = raw)
  }
  if (is.null(raw$label)) {
    stop_spec("option ", index, " needs a label")
  }
  label <- yaml_text(raw$label)
  if (style == "plain") {
    canonical <- label
    token <- label
  } else {
    canonical <- paste0(LETTERS[[index]], ". ", label)
    token <- paste0(" ", LETTERS[[index]])
  }
  list(
    label = label,
    canonical = if (is.null(raw$canonical)) canonical else yaml_text(raw$canonical),
    token = if (is.null(raw$token)) token else yaml_text(raw$token),
    position = if (is.null(raw$position)) index - 1 else as.double(raw$position)
  )
}

question_from_list <- function(raw) {
  for (required in c("id", "text", "options")) {
    if (is.null(raw[[required]])) {
      stop_spec("a question needs '", required, "'")
    }
  }
  id <- yaml_text(raw$id)
  style <- yaml_text(raw$answer_style %||% "lettered")
  if (!style %in% c("lettered", "plain")) {
    stop_spec(id, ": answer_style must be 'lettered' or 'plain'")
  }
  entries <- raw$options
  if (length(entries) < 2L) {
    stop_spec(id, ": a question needs at least two options")
  }
  options <- lapply(seq_along(entries), function(index) parse_option(entries[[index]], index, style))
  labels <- vapply(options, function(option) option$label, character(1))
  if (anyDuplicated(labels)) {
    stop_spec(id, ": option labels repeat")
  }
  positions <- vapply(options, function(option) option$position, numeric(1))
  if (any(diff(positions) <= 0)) {
    stop_spec(id, ": option positions must increase")
  }
  known <- c("id", "text", "options", "label", "ordinal", "ntp_text", "answer_suffix", "joiner", "answer_style")
  structure(
    list(
      id = id,
      text = yaml_text(raw$text),
      label = yaml_text(raw$label %||% raw$id),
      ordinal = isTRUE(as.logical(raw$ordinal %||% TRUE)),
      ntp_text = if (is.null(raw$ntp_text)) NULL else yaml_text(raw$ntp_text),
      answer_suffix = yaml_text(raw$answer_suffix %||% ""),
      joiner = yaml_text(raw$joiner %||% " or "),
      labels = labels,
      canonical = vapply(options, function(option) option$canonical, character(1)),
      tokens = vapply(options, function(option) option$token, character(1)),
      positions = positions,
      extra = raw[setdiff(names(raw), known)]
    ),
    class = "popfidelity_question"
  )
}

questions_from_list <- function(raw) {
  version <- as.numeric(raw$schema_version %||% 1)
  if (version != 1) {
    stop_spec("questions spec version ", version, " is not 1")
  }
  entries <- raw$questions
  if (!length(entries)) {
    stop_spec("a questions spec needs a non-empty 'questions' list")
  }
  questions <- lapply(entries, question_from_list)
  ids <- vapply(questions, function(question) question$id, character(1))
  if (anyDuplicated(ids)) {
    stop_spec("question ids repeat")
  }
  stats::setNames(questions, ids)
}

#' Read a questions YAML spec into questions keyed by id
#'
#' @param path Path to the YAML file.
#' @return A named list of `popfidelity_question` objects.
#' @export
read_questions <- function(path) {
  raw <- read_yaml_spec(path)
  if (!is.list(raw)) {
    stop_spec(path, " is not a questions spec")
  }
  questions_from_list(raw)
}

question_normalise <- function(question, values) {
  text <- trimws(as.character(values))
  if (is.numeric(values)) {
    whole <- !is.na(values) & is.finite(values) & values == round(values)
    integer_text <- ifelse(whole, format(values, scientific = FALSE, trim = TRUE), NA_character_)
    use_integer <- whole & integer_text %in% question$labels
    text[use_integer] <- integer_text[use_integer]
  }
  text[is.na(values) | text == "" | tolower(text) %in% c("nan", "na", "<na>", "none")] <- NA_character_
  text
}

question_label_index <- function(question, values) {
  labels <- question_normalise(question, values)
  index <- match(labels, question$labels)
  unknown <- !is.na(labels) & is.na(index)
  if (any(unknown)) {
    stop_spec(
      question$id, ": '", labels[unknown][[1L]], "' is not one of ",
      paste(question$labels, collapse = ", ")
    )
  }
  index
}

question_canonical_index <- function(question, answers) {
  match(tolower(trimws(as.character(answers))), tolower(question$canonical))
}

#' @export
print.popfidelity_question <- function(x, ...) {
  cat("<popfidelity_question> ", x$id, ": ", length(x$labels), " options (",
    paste(utils::head(x$labels, 6L), collapse = ", "),
    if (length(x$labels) > 6L) ", ..." else "", ")\n",
    sep = ""
  )
  invisible(x)
}
