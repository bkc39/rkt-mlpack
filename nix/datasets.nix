# The datasets-core package: mlpack-lib turns its tables into matrices.
{ fetchFromGitHub, runCommand }:

let
  datasets = fetchFromGitHub {
    owner = "bkc39";
    repo = "datasets";
    rev = "e1054e2cfb85ea25088a4c3b051d05428f43cb12";
    hash = "sha256-gXhKFm6mUplm8Rx+VhWG8aiSrAx++oVQynPVD2Q5KN0=";
  };
in
runCommand "datasets-core" { } "cp -r ${datasets}/datasets-core $out"
