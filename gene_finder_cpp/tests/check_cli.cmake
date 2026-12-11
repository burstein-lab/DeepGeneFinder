# dgf_infer's --help / --version / usage-error exit codes, and the wiki's copy
# of --help (wiki/CLI-Reference.md must match the binary exactly). No GPU: every
# case exits before CUDA start-up. cmake -DDGF_INFER=<dgf_infer>
# -DWIKI=<CLI-Reference.md> -P check_cli.cmake

set(failures 0)
function(run_case name expect_rc stdout_regex stderr_regex)
  execute_process(
    COMMAND ${DGF_INFER} ${ARGN}
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
  set(ok TRUE)
  if(NOT rc EQUAL expect_rc)
    set(ok FALSE)
  endif()
  if(stdout_regex STREQUAL "<empty>")
    if(NOT out STREQUAL "")
      set(ok FALSE)
    endif()
  elseif(NOT out MATCHES "${stdout_regex}")
    set(ok FALSE)
  endif()
  if(NOT err MATCHES "${stderr_regex}")
    set(ok FALSE)
  endif()
  if(NOT ok)
    message(SEND_ERROR "${name}: exit ${rc} (want ${expect_rc})\n"
                       "stdout: ${out}\nstderr: ${err}")
  else()
    message(STATUS "ok: ${name}")
  endif()
endfunction()

run_case("--help" 0 "^Usage: dgf_infer " "^$" --help)
run_case("--version" 0 "^dgf_infer [0-9]+\\.[0-9]+\\.[0-9]+ \\(CUDA runtime"
         "^$" --version)
run_case(
  "unknown option"
  1
  "<empty>"
  "unrecognized option.*Usage: dgf_infer"
  --bogus
  a
  b
  c)
run_case("two positionals" 1 "<empty>" "expected 3 positional arguments" a b)
run_case(
  "four positionals"
  1
  "<empty>"
  "expected 3 positional arguments"
  a
  b
  c
  d)
run_case(
  "--serve with two positionals"
  1
  "<empty>"
  "--serve takes exactly one positional"
  --serve
  a
  b)
run_case(
  "--manifest with two positionals"
  1
  "<empty>"
  "--manifest takes exactly one positional"
  --manifest
  m.tsv
  a
  b)
run_case(
  "-m 2k"
  1
  "<empty>"
  "invalid value for -m: '2k' is not an integer"
  -m
  2k
  a
  b
  c)
run_case(
  "--genetic-code 11x"
  1
  "<empty>"
  "invalid value for --genetic-code"
  --genetic-code
  11x
  a
  b
  c)
run_case(
  "--pipelines 0"
  1
  "<empty>"
  "--pipelines must be"
  --pipelines
  0
  a
  b
  c)
run_case(
  "--wis-weight foo"
  1
  "<empty>"
  "--wis-weight must be"
  --wis-weight
  foo
  a
  b
  c)
run_case(
  "--overlap-budget -1"
  1
  "<empty>"
  "--overlap-budget must be >= 0"
  --overlap-budget
  -1
  a
  b
  c)

# The wiki's ```text block after "## C++ CLI" is `dgf_infer --help`.
execute_process(COMMAND ${DGF_INFER} --help OUTPUT_VARIABLE help)
execute_process(COMMAND ${DGF_INFER} --version OUTPUT_VARIABLE version)
file(READ ${WIKI} wiki)
string(FIND "${wiki}" "## C++ CLI" sec)
if(sec LESS 0)
  message(FATAL_ERROR "${WIKI}: no '## C++ CLI' section")
endif()
string(SUBSTRING "${wiki}" ${sec} -1 wiki)
string(FIND "${wiki}" "```text\n" b)
string(SUBSTRING "${wiki}" ${b} -1 wiki)
string(LENGTH "```text\n" skip)
string(SUBSTRING "${wiki}" ${skip} -1 wiki)
string(FIND "${wiki}" "```" e)
string(SUBSTRING "${wiki}" 0 ${e} block)
if(NOT block STREQUAL help)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dgf_infer_help.txt "${help}")
  message(
    SEND_ERROR
      "wiki/CLI-Reference.md's `dgf_infer --help` block differs from the "
      "binary's (written to ${CMAKE_CURRENT_BINARY_DIR}/dgf_infer_help.txt): "
      "paste the binary's text into the wiki")
else()
  message(STATUS "ok: wiki --help block matches")
endif()
string(REGEX MATCH "^dgf_infer [0-9.]+" ver "${version}")
file(READ ${WIKI} whole)
string(FIND "${whole}" "`${ver} (CUDA runtime" vpos)
if(vpos LESS 0)
  message(SEND_ERROR "wiki/CLI-Reference.md does not name `${ver} (CUDA "
                     "runtime ...)` (the binary's --version)")
endif()
