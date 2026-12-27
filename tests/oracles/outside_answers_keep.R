# NEON: Shared by the outside_answers_*.R scripts: where the books are, and how an answer is kept.
# NEON: keep() replaces one library's answers in tests/fixtures/outside_answers.json, 12 significant digits.
suppressMessages(library(jsonlite))
book <- function(name) read.csv(file.path("tests", "fixtures", "outside_answers", paste0(name, ".csv")), stringsAsFactors=TRUE)
keep <- function(library, packages, cases) {
  file <- file.path("tests", "fixtures", "outside_answers.json")
  all <- if (file.exists(file)) fromJSON(file, simplifyVector=FALSE) else list()
  versions <- as.list(sapply(packages, function(p) as.character(packageVersion(p)))); versions$R <- paste(R.version$major, R.version$minor, sep=".")
  all[[library]] <- c(list(versions=versions), cases); all <- all[order(names(all))]
  line <- function(v) toJSON(v, digits=I(12), auto_unbox=TRUE, null="null", na="null")
  one <- function(name) paste0(" ", toJSON(unbox(name)), ": {\n", paste0("  ", sapply(names(all[[name]]), function(k) paste0(toJSON(unbox(k)), ": ", line(all[[name]][[k]]))), collapse=",\n"), "\n }")
  writeLines(paste0("{\n", paste(sapply(names(all), one), collapse=",\n"), "\n}"), file)
}
