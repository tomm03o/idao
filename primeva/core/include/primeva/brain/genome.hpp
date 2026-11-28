#pragma once

// Genome ("DNA") of a creature: diploid, polygenic, with pleiotropic loci.
//
// Model (quantitative genetics, Falconer & Mackay):
//   phenotype P_t = species mean + G_t + E_t
//   G_t = sum over the trait's own loci of (a1 + a2)          additive effects
//       + sum over pleiotropic loci p of w[p][t] * (a1 + a2)   genetic correlations
//   E_t ~ N(0, sigma_E), sigma_E = sigma_G sqrt((1 - h^2) / h^2)  (developmental noise, fixed at birth)
// Inheritance: free recombination (each locus passes one random allele of
// each parent), per-allele mutation with probability mu and Gaussian effect.
// Personality "syndromes" (Sih et al. 2004) arise from pleiotropy: a boldness
// locus raises aggression and curiosity and lowers fear; a pace-of-life locus
// couples body size, slower maturation and smaller clutches.
//
// Everything is deterministic given the RNG streams of the creatures.

#include <array>
#include <cstdint>
#include <string_view>

#include "primeva/hash.hpp"

namespace primeva::brain {

enum class Trait : uint8_t {
  // personality (deviation added to the species instinct means)
  Aggression, Fear, Curiosity, Territoriality, Sociability, Patience, Playfulness,
  // body and senses (log-multipliers: value v -> factor exp(v))
  BodySize, Speed, Vision, Hearing, Smell,
  // life history
  Maturation, Fecundity, ParentalCare,
  // nervous system
  PainSensitivity, LearningRate, SocialLearning, WorkingMemory,
  // physiology
  Metabolism,
  // learning predispositions (Baldwin effect / genetic assimilation): talent,
  // invention propensity and, above a threshold, innate knowledge of the
  // techniques of one category
  PredCooperativeHunt, PredAmbush, PredPursuit, PredCapture, PredHerdDefense, PredEvasion,
  Count
};
inline constexpr int kTraitCount = static_cast<int>(Trait::Count);
std::string_view trait_name(Trait t);

struct TraitSpec {
  Trait trait;
  float sd_genetic;   // additive genetic SD of the founders
  float h2;           // narrow-sense heritability
  float lo, hi;       // clamp of the phenotypic value
};
const TraitSpec& trait_spec(Trait t);

inline constexpr int kLociPerTrait = 6;
inline constexpr int kPleiotropicLoci = 4;
inline constexpr int kLoadLoci = 12;  // recessive deleterious loci (genetic load -> inbreeding depression)

struct Genome {
  // allele effects: [trait][locus][copy]
  std::array<std::array<std::array<float, 2>, kLociPerTrait>, kTraitCount> loci{};
  std::array<std::array<float, 2>, kPleiotropicLoci> pleio{};
  std::array<std::array<uint8_t, 2>, kLoadLoci> load{};  // 1 = deleterious allele

  float genotypic_value(Trait t) const;

  // Founder genome with standing variation (sd_genetic per trait).
  static Genome founder(Rng& rng);
  // Child of two parents: recombination + mutation.
  // Mutation: per allele copy with probability `mutation_rate`, Gaussian effect
  // of `mutation_scale` allele SDs; 5% of mutations are of large effect (x3).
  static Genome offspring(const Genome& mother, const Genome& father, Rng& rng, float mutation_rate = 0.002f,
                          float mutation_scale = 0.6f);
  // Expected heterozygosity proxy: mean |a1 - a2| over all loci (diversity metric).
  float heterozygosity() const;
  // Number of load loci homozygous for the deleterious allele (expressed load).
  int homozygous_load() const;
};

// Phenotypic values, fixed at birth (genotype + developmental noise).
struct Phenotype {
  std::array<float, kTraitCount> value{};
  float operator[](Trait t) const { return value[static_cast<size_t>(t)]; }
  float factor(Trait t) const;  // exp(value) for multiplicative traits
};
Phenotype express(const Genome& g, Rng& rng);

// Gaussian sample from deterministic arithmetic (Box-Muller with dmath).
float gaussian(Rng& rng);

}  // namespace primeva::brain
