#!/usr/bin/env bash
# The native packages, and what their archives are made from.
# shellcheck disable=SC2034
natives=(mlpack-{{x86_64,aarch64}-linux,aarch64-macosx})
native_sources=(
  shim
  flake.{nix,lock}
  nix
  scripts/release/{build-linux,build-macos,compile-linux,package}.sh
  LICENSE
  "${natives[@]}"
)
