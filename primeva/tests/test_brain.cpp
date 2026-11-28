#include <cmath>
#include <string>

#include "primeva/brain/ecosystem.hpp"
#include "primeva/json.hpp"
#include "test.hpp"

using namespace primeva;
using namespace primeva::brain;

namespace {
std::string root() {
  for (const char* r : {".", "..", "../.."}) {
    std::FILE* f = std::fopen((std::string(r) + "/data/brain/techniques.json").c_str(), "r");
    if (f) { std::fclose(f); return r; }
  }
  return ".";
}
struct Data {
  std::vector<SpeciesProfile> species;
  TechniqueLibrary lib;
  bool ok = false;
};
const Data& data() {
  static Data d = [] {
    Data x;
    std::string err;
    x.ok = load_species(root() + "/data/creatures/creatures.json", x.species, &err) && x.lib.load(root() + "/data/brain/techniques.json", &err);
    if (!x.ok) std::printf("    data load error: %s\n", err.c_str());
    return x;
  }();
  return d;
}
}  // namespace

PTEST(json_parser_strict_and_complete) {
  const auto v = json::parse(R"({"a": [1, 2.5e1, -0.5, true, false, null], "s": "x\u00e8\n\"q\"", "o": {"k": {}}})");
  CHECK(v.has_value());
  if (v) {
    CHECK((*v)["a"].size() == 6);
    CHECK((*v)["a"][1].num() == 25.0);
    CHECK((*v)["a"][2].num() == -0.5);
    CHECK((*v)["a"][3].boolean());
    CHECK((*v)["a"][5].is_null());
    CHECK((*v)["s"].str() == "x\xc3\xa8\n\"q\"");
    CHECK((*v)["o"]["k"].is_object());
    CHECK((*v)["missing"].is_null());
  }
  json::ParseError e;
  CHECK(!json::parse("{\"a\": 01}", &e).has_value());       // leading zero
  CHECK(!json::parse("[1, 2,]", &e).has_value());            // trailing comma
  CHECK(!json::parse("{\"a\": \"\\x\"}", &e).has_value());   // bad escape
  CHECK(!json::parse("[1] 2", &e).has_value());              // trailing data
  CHECK(!json::parse("\"\\ud800\"", &e).has_value());        // lone surrogate
  std::string deep(1000, '[');
  CHECK(!json::parse(deep, &e).has_value());                 // depth limit, no stack overflow
}

PTEST(brain_data_loads_and_is_consistent) {
  const Data& d = data();
  CHECK(d.ok);
  CHECK(d.species.size() >= 72);
  CHECK(d.lib.size() >= 15);
  const SpeciesProfile* pal = find_species(d.species, "pallidrake");
  CHECK(pal != nullptr);
  if (pal) {
    CHECK(pal->cognition_tier >= 3);           // pack carnivore -> imitation
    CHECK(pal->bonds.alloparental);
    CHECK(pal->sprint_speed > 2.f && pal->sprint_speed < 20.f);
  }
  for (const auto& s : d.species) {
    CHECK(s.cognition_tier >= 1 && s.cognition_tier <= 4);
    CHECK(s.bonds.clutch >= 1 && s.bonds.clutch <= 5);
    CHECK(s.bonds.maturation_days > 0.f);
  }
}

PTEST(offspring_inherit_genes_not_knowledge) {
  const Data& d = data();
  const SpeciesProfile* pal = find_species(d.species, "pallidrake");
  if (!pal) return;
  Mind mom = make_mind(1, *pal, d.lib, 7), dad = make_mind(2, *pal, d.lib, 7);
  const int pf = d.lib.find("pack_flank");
  KnownTechnique k;
  k.tech = static_cast<uint16_t>(pf);
  k.mastery = 0.9f;
  k.source = Source::Discovered;
  mom.known.push_back(k);
  for (uint32_t id = 10; id < 60; ++id) {
    const Mind c = make_offspring(id, *pal, d.lib, 7, mom, &dad, 0.f);  // no mutation
    CHECK(c.juvenile && c.generation == 1 && c.mother == 1 && c.father == 2);
    CHECK(c.known_index(static_cast<uint16_t>(pf)) < 0);  // culture is not genetic
    // Mendel: first copy from the mother's pair, second from the father's pair
    for (int t = 0; t < kTraitCount; ++t)
      for (int l = 0; l < kLociPerTrait; ++l) {
        const auto& cl = c.genome.loci[static_cast<size_t>(t)][static_cast<size_t>(l)];
        const auto& ml = mom.genome.loci[static_cast<size_t>(t)][static_cast<size_t>(l)];
        const auto& fl = dad.genome.loci[static_cast<size_t>(t)][static_cast<size_t>(l)];
        CHECK(cl[0] == ml[0] || cl[0] == ml[1]);
        CHECK(cl[1] == fl[0] || cl[1] == fl[1]);
      }
  }
}

PTEST(heritability_matches_quantitative_genetics) {
  // Falconer: slope of offspring on mid-parent = 1 for genotypic (additive)
  // values and = h^2 for phenotypes. Large sample, tolerance from sampling error.
  Rng rng(99);
  const int families = 3000;
  double sxg = 0, syg = 0, sxxg = 0, sxyg = 0, sxp = 0, syp = 0, sxxp = 0, sxyp = 0;
  const Trait t = Trait::BodySize;  // h2 = 0.55, wide clamp
  for (int f = 0; f < families; ++f) {
    const Genome m = Genome::founder(rng), p = Genome::founder(rng);
    const Phenotype pm = express(m, rng), pp = express(p, rng);
    const Genome c = Genome::offspring(m, p, rng, 0.f);
    const Phenotype pc = express(c, rng);
    const double xg = 0.5 * (m.genotypic_value(t) + p.genotypic_value(t)), yg = c.genotypic_value(t);
    const double xp = 0.5 * (pm[t] + pp[t]), yp = pc[t];
    sxg += xg; syg += yg; sxxg += xg * xg; sxyg += xg * yg;
    sxp += xp; syp += yp; sxxp += xp * xp; sxyp += xp * yp;
  }
  const double n = families;
  const double slope_g = (sxyg - sxg * syg / n) / (sxxg - sxg * sxg / n);
  const double slope_p = (sxyp - sxp * syp / n) / (sxxp - sxp * sxp / n);
  std::printf("    genotypic slope %.3f (expect 1), phenotypic slope %.3f (expect h2=%.2f)\n", slope_g, slope_p, trait_spec(t).h2);
  CHECK(std::abs(slope_g - 1.0) < 0.12);
  CHECK(std::abs(slope_p - trait_spec(t).h2) < 0.07);
}

PTEST(inbreeding_expresses_recessive_load) {
  Rng rng(5);
  // Sibling mating increases homozygosity of rare recessive alleles.
  double outbred = 0, inbred = 0;
  const int reps = 400;
  for (int r = 0; r < reps; ++r) {
    const Genome a = Genome::founder(rng), b = Genome::founder(rng), x = Genome::founder(rng), y = Genome::founder(rng);
    const Genome s1 = Genome::offspring(a, b, rng, 0.f), s2 = Genome::offspring(a, b, rng, 0.f);
    const Genome u1 = Genome::offspring(x, y, rng, 0.f);
    inbred += Genome::offspring(s1, s2, rng, 0.f).homozygous_load();
    outbred += Genome::offspring(s1, u1, rng, 0.f).homozygous_load();
  }
  std::printf("    mean expressed load: inbred %.3f vs outbred %.3f\n", inbred / reps, outbred / reps);
  CHECK(inbred > 1.5 * outbred);
}

PTEST(ecosystem_is_deterministic) {
  const Data& d = data();
  auto run = [&]() {
    EcoConfig cfg;
    cfg.seed = 123;
    cfg.reproduction = true;
    cfg.immigration = false;
    Ecosystem e(cfg, d.species, d.lib);
    e.add_group("pallidrake", 5, 600, 800);
    e.add_group("rhynchon", 8, 800, 800);
    for (int k = 0; k < 6000; ++k) e.step();
    return e.state_hash();
  };
  const uint64_t a = run(), b = run();
  CHECK(a == b);
}

PTEST(bonds_attachment_and_social_learning_by_bond) {
  const Data& d = data();
  const SpeciesProfile* pal = find_species(d.species, "pallidrake");
  if (!pal) return;
  Mind young = make_mind(5, *pal, d.lib, 3);
  young.juvenile = true;
  young.strengthen(1, BondKind::Parent, 0.6f);
  young.strengthen(1, BondKind::Parent, 0.6f);
  CHECK(std::abs(young.bond_with(1) - 1.0f) < 1e-6f);  // clamped
  CHECK(young.bond_with(99) == 0.f);
  young.owner = 1000000;
  young.bond = 0.5f;
  young.strengthen(1000000, BondKind::Owner, 0.2f);
  CHECK(std::abs(young.bond_with(1000000) - 0.7f) < 1e-6f);
  // follow_attachment is only usable with an attachment figure
  const TechniqueDef& follow = d.lib[static_cast<size_t>(d.lib.find("follow_attachment"))];
  CHECK(!can_use(follow, *pal, young));
  young.attachment = 1;
  CHECK(can_use(follow, *pal, young));
  // provisioning only for parents with dependents
  const TechniqueDef& prov = d.lib[static_cast<size_t>(d.lib.find("provision_young"))];
  Mind adult = make_mind(6, *pal, d.lib, 3);
  CHECK(!can_use(prov, *pal, adult));
  adult.dependents = 2;
  CHECK(can_use(prov, *pal, adult));
  // imitation needs repeated exposures: one observation never suffices
  LearningParams lp;
  const int pf = d.lib.find("pack_flank");
  Mind obs = make_mind(7, *pal, d.lib, 3);
  CHECK(!observe(obs, *pal, d.lib, static_cast<uint16_t>(pf), 1, 0.9f, 0, 1.f, 1.f, true, lp));
  int acquired_after = -1;
  for (int k = 2; k <= 60 && acquired_after < 0; ++k)
    if (observe(obs, *pal, d.lib, static_cast<uint16_t>(pf), 1, 0.9f, 0, 1.f, 1.f, true, lp)) acquired_after = k;
  CHECK(acquired_after >= 4);
  CHECK(obs.mastery_of(static_cast<uint16_t>(pf)) <= 0.45f);
}

PTEST(genetic_assimilation_makes_learned_technique_innate) {
  // Baldwin effect / Waddington: high heritable predisposition for cooperative
  // hunting -> pack_flank is known from birth (source Assimilated).
  const Data& d = data();
  const SpeciesProfile* pal = find_species(d.species, "pallidrake");
  if (!pal) return;
  const uint16_t pf = static_cast<uint16_t>(d.lib.find("pack_flank"));
  Mind mom = make_mind(1, *pal, d.lib, 3), dad = make_mind(2, *pal, d.lib, 3);
  auto set_pred = [](Mind& m, float allele) {
    for (auto& l : m.genome.loci[static_cast<size_t>(Trait::PredCooperativeHunt)]) l = {allele, allele};
  };
  set_pred(mom, 0.12f);
  set_pred(dad, 0.12f);
  int assimilated = 0;
  for (uint32_t id = 10; id < 40; ++id) {
    const Mind c = make_offspring(id, *pal, d.lib, 3, mom, &dad, 0.f);
    const int k = c.known_index(pf);
    if (k >= 0 && c.known[static_cast<size_t>(k)].source == Source::Assimilated) ++assimilated;
  }
  CHECK(assimilated >= 28);  // predisposition ~1.4 >> threshold (developmental noise aside)
  set_pred(mom, 0.f);
  set_pred(dad, 0.f);
  int innate = 0;
  for (uint32_t id = 50; id < 80; ++id) innate += make_offspring(id, *pal, d.lib, 3, mom, &dad, 0.f).known_index(pf) >= 0 ? 1 : 0;
  CHECK(innate <= 1);
}
