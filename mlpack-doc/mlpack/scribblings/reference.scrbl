#lang scribble/manual

@title[#:tag "reference" #:style 'toc]{Reference}

@defmodule[mlpack #:no-declare]

This module provides everything below but @secref["extras"]. Each section's own module
provides that section's part.

@local-table-of-contents[]

@include-section["core.scrbl"]
@include-section["table.scrbl"]
@include-section["cluster.scrbl"]
@include-section["decomposition.scrbl"]
@include-section["density.scrbl"]
@include-section["mixture.scrbl"]
@include-section["naive-bayes.scrbl"]
@include-section["neighbors.scrbl"]
@include-section["preprocessing.scrbl"]
@include-section["tree.scrbl"]
@include-section["forest.scrbl"]
@include-section["boosting.scrbl"]
@include-section["model.scrbl"]
@include-section["extras.scrbl"]
