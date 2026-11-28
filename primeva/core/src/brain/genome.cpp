#include "primeva/brain/genome.hpp"

#include <algorithm>
#include <cmath>

#include "primeva/dmath.hpp"

namespace primeva::brain {

namespace {
constexpr std::array<std::string_view, kTraitCount> kNames = {
    "aggression", "fear", "curiosity", "territoriality", "sociability", "patience", "playfulness",
    "body_size", "speed", "vision", "hearing", "smell",
    "maturation", "fecundity", "parental_care",
    "pain_sensitivity", "learning_rate", "social_learning", "working_memory",
    "metabolism",
    "pred_cooperative_hunt", "pred_ambush", "pred_pursuit", "pred_capture", "pred_herd_defense", "pred_evasion"};

// Heritabilities from the literature: animal personality h^2 ~ 0.3-0.5
// (Dochtermann et al. 2015 meta-analysis ~0.52 for repeatable behaviours,
// ~0.3 typical), morphology ~0.4-0.6, life history ~0.1-0.3 (Mousseau & Roff
// 1987). Genetic SDs are in phenotype units (instinct 0..1 scale, or log
// factors for multiplicative traits: 0.08 = +-8% per SD).
constexpr std::array<TraitSpec, kTraitCount> kSpecs = {{
    {Trait::Aggression, 0.07f, 0.35f, -0.5f, 0.5f},
    {Trait::Fear, 0.07f, 0.35f, -0.5f, 0.5f},
    {Trait::Curiosity, 0.07f, 0.30f, -0.5f, 0.5f},
    {Trait::Territoriality, 0.06f, 0.30f, -0.5f, 0.5f},
    {Trait::Sociability, 0.05f, 0.30f, -0.5f, 0.5f},
    {Trait::Patience, 0.06f, 0.30f, -0.5f, 0.5f},
    {Trait::Playfulness, 0.06f, 0.25f, -0.5f, 0.5f},
    {Trait::BodySize, 0.08f, 0.55f, -0.5f, 0.5f},
    {Trait::Speed, 0.05f, 0.45f, -0.3f, 0.3f},
    {Trait::Vision, 0.10f, 0.45f, -0.6f, 0.6f},
    {Trait::Hearing, 0.10f, 0.45f, -0.6f, 0.6f},
    {Trait::Smell, 0.10f, 0.45f, -0.6f, 0.6f},
    {Trait::Maturation, 0.08f, 0.25f, -0.5f, 0.5f},
    {Trait::Fecundity, 0.12f, 0.15f, -0.8f, 0.8f},
    {Trait::ParentalCare, 0.10f, 0.25f, -0.7f, 0.7f},
    {Trait::PainSensitivity, 0.12f, 0.35f, -0.8f, 0.8f},
    {Trait::LearningRate, 0.10f, 0.30f, -0.7f, 0.7f},
    {Trait::SocialLearning, 0.12f, 0.30f, -0.8f, 0.8f},
    {Trait::WorkingMemory, 0.10f, 0.40f, -0.6f, 0.6f},
    {Trait::Metabolism, 0.05f, 0.40f, -0.3f, 0.3f},
    {Trait::PredCooperativeHunt, 0.08f, 0.30f, -0.8f, 0.8f},
    {Trait::PredAmbush, 0.08f, 0.30f, -0.8f, 0.8f},
    {Trait::PredPursuit, 0.08f, 0.30f, -0.8f, 0.8f},
    {Trait::PredCapture, 0.08f, 0.30f, -0.8f, 0.8f},
    {Trait::PredHerdDefense, 0.08f, 0.30f, -0.8f, 0.8f},
    {Trait::PredEvasion, 0.08f, 0.30f, -0.8f, 0.8f},
}};

// Pleiotropic loci: effect weights on traits (genetic correlations).
//  0 boldness:      +aggression +curiosity -fear -pain_sensitivity
//  1 pace-of-life:  +body_size +maturation -fecundity -metabolism(efficiency)
//  2 sociality:     +sociability +social_learning +parental_care -territoriality
//  3 sensory/brain: +vision +working_memory +learning_rate +metabolism (costly brain)
struct PleioEffect { Trait t; float w; };
constexpr std::array<std::array<PleioEffect, 4>, kPleiotropicLoci> kPleio = {{
    {{{Trait::Aggression, 0.05f}, {Trait::Curiosity, 0.04f}, {Trait::Fear, -0.05f}, {Trait::PainSensitivity, -0.06f}}},
    {{{Trait::BodySize, 0.05f}, {Trait::Maturation, 0.05f}, {Trait::Fecundity, -0.06f}, {Trait::Metabolism, -0.02f}}},
    {{{Trait::Sociability, 0.04f}, {Trait::SocialLearning, 0.07f}, {Trait::ParentalCare, 0.06f}, {Trait::Territoriality, -0.04f}}},
    {{{Trait::Vision, 0.05f}, {Trait::WorkingMemory, 0.06f}, {Trait::LearningRate, 0.05f}, {Trait::Metabolism, 0.02f}}},
}};

constexpr float kPleioAlleleSd = 0.7f;  // allele SD of pleiotropic loci (weights above scale them)
}  // namespace

std::string_view trait_name(Trait t) { return kNames[static_cast<size_t>(t)]; }
const TraitSpec& trait_spec(Trait t) { return kSpecs[static_cast<size_t>(t)]; }

float gaussian(Rng& rng) {
  // Box-Muller using deterministic transcendental functions.
  const double u1 = std::max(1e-12, rng.uniform()), u2 = rng.uniform();
  return static_cast<float>(std::sqrt(-2.0 * dmath::log(u1)) * dmath::cos(dmath::kTwoPi * u2));
}

float Genome::genotypic_value(Trait t) const {
  const size_t ti = static_cast<size_t>(t);
  float g = 0.f;
  for (const auto& l : loci[ti]) g += l[0] + l[1];
  for (int p = 0; p < kPleiotropicLoci; ++p)
    for (const auto& e : kPleio[static_cast<size_t>(p)])
      if (e.t == t) g += e.w * (pleio[static_cast<size_t>(p)][0] + pleio[static_cast<size_t>(p)][1]);
  return g;
}

Genome Genome::founder(Rng& rng) {
  Genome g;
  for (int t = 0; t < kTraitCount; ++t) {
    // per-allele SD so that Var(sum of 2L alleles) = sd_genetic^2
    const float sa = kSpecs[static_cast<size_t>(t)].sd_genetic / std::sqrt(2.f * kLociPerTrait);
    for (auto& l : g.loci[static_cast<size_t>(t)]) { l[0] = sa * gaussian(rng); l[1] = sa * gaussian(rng); }
  }
  for (auto& p : g.pleio) { p[0] = kPleioAlleleSd * gaussian(rng); p[1] = kPleioAlleleSd * gaussian(rng); }
  // standing genetic load: deleterious recessive alleles at low frequency
  for (auto& l : g.load) { l[0] = rng.uniform() < 0.05 ? 1 : 0; l[1] = rng.uniform() < 0.05 ? 1 : 0; }
  return g;
}

int Genome::homozygous_load() const {
  int n = 0;
  for (const auto& l : load) n += (l[0] && l[1]) ? 1 : 0;
  return n;
}

Genome Genome::offspring(const Genome& mother, const Genome& father, Rng& rng, float mutation_rate, float mutation_scale) {
  Genome c;
  auto inherit = [&](const std::array<float, 2>& m, const std::array<float, 2>& f, float allele_sd) {
    std::array<float, 2> out{m[rng.next() & 1u], f[rng.next() & 1u]};
    for (auto& a : out)
      if (rng.uniform() < mutation_rate) a += (rng.uniform() < 0.05 ? 3.f : 1.f) * mutation_scale * allele_sd * gaussian(rng);
    return out;
  };
  for (int t = 0; t < kTraitCount; ++t) {
    const float sa = kSpecs[static_cast<size_t>(t)].sd_genetic / std::sqrt(2.f * kLociPerTrait);
    for (int l = 0; l < kLociPerTrait; ++l)
      c.loci[static_cast<size_t>(t)][static_cast<size_t>(l)] =
          inherit(mother.loci[static_cast<size_t>(t)][static_cast<size_t>(l)], father.loci[static_cast<size_t>(t)][static_cast<size_t>(l)], sa);
  }
  for (int p = 0; p < kPleiotropicLoci; ++p)
    c.pleio[static_cast<size_t>(p)] = inherit(mother.pleio[static_cast<size_t>(p)], father.pleio[static_cast<size_t>(p)], kPleioAlleleSd);
  for (int l = 0; l < kLoadLoci; ++l) {
    const auto& ml = mother.load[static_cast<size_t>(l)];
    const auto& fl = father.load[static_cast<size_t>(l)];
    auto& cl = c.load[static_cast<size_t>(l)];
    cl[0] = ml[rng.next() & 1u];
    cl[1] = fl[rng.next() & 1u];
    for (auto& a : cl)
      if (rng.uniform() < 0.1 * mutation_rate) a = 1;  // new deleterious mutations (back-mutation neglected)
  }
  return c;
}

float Genome::heterozygosity() const {
  double s = 0.0;
  int n = 0;
  for (int t = 0; t < kTraitCount; ++t) {
    const float sa = kSpecs[static_cast<size_t>(t)].sd_genetic / std::sqrt(2.f * kLociPerTrait);
    for (const auto& l : loci[static_cast<size_t>(t)]) { s += std::abs(l[0] - l[1]) / sa; ++n; }
  }
  return static_cast<float>(s / n);
}

float Phenotype::factor(Trait t) const { return static_cast<float>(dmath::exp(value[static_cast<size_t>(t)])); }

// Total founder genetic variance of a trait: own loci + pleiotropic loci.
// The environmental variance is set from it so the realised heritability
// equals the specified h^2 (verified by the heritability test).
float total_genetic_variance(Trait t) {
  double v = static_cast<double>(kSpecs[static_cast<size_t>(t)].sd_genetic) * kSpecs[static_cast<size_t>(t)].sd_genetic;
  for (const auto& locus : kPleio)
    for (const auto& e : locus)
      if (e.t == t) v += static_cast<double>(e.w) * e.w * 2.0 * kPleioAlleleSd * kPleioAlleleSd;
  return static_cast<float>(v);
}

Phenotype express(const Genome& g, Rng& rng) {
  Phenotype p;
  for (int t = 0; t < kTraitCount; ++t) {
    const TraitSpec& s = kSpecs[static_cast<size_t>(t)];
    const float sd_env = std::sqrt(total_genetic_variance(static_cast<Trait>(t)) * (1.f - s.h2) / s.h2);
    const float v = g.genotypic_value(static_cast<Trait>(t)) + sd_env * gaussian(rng);
    p.value[static_cast<size_t>(t)] = std::clamp(v, s.lo, s.hi);
  }
  return p;
}

}  // namespace primeva::brain
