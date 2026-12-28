{ racketTools }:
{
  projectRootFile = "flake.nix";

  programs = {
    actionlint.enable = true;
    clang-format = {
      enable = true;
      includes = [
        "*.cpp"
        "*.h"
        "*.hpp"
      ];
    };
    nixfmt.enable = true;
    ruff-check.enable = true;
    ruff-format.enable = true;
    shellcheck = {
      enable = true;
      external-sources = true;
      source-path = "SCRIPTDIR";
    };
    shfmt = {
      enable = true;
      indent_size = 2;
    };
  };

  settings.formatter.shfmt.options = [ "-ci" ];
  settings.formatter.raco-fmt = {
    command = "${racketTools}/bin/raco-fmt";
    options = [ "-i" ];
    includes = [ "*.rkt" ];
  };

  settings.global.excludes = [
    ".clang-format"
    ".gitignore"
    "*.md"
    "*.rktd"
    "*.scrbl"
    "LICENSE"
    "flake.lock"
  ];
}
