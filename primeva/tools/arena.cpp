// primeva_arena — the versatile gym for creature brains and evolution.
//
//   primeva_arena run <scenario.json> [--seeds N] [--jobs K] [--days D] [--out DIR]
//
// A scenario (data/arenas/*.json) describes habitat, populations, ecology,
// learning parameters, technique overrides and owners. Each seed runs in its
// own process (parallel); results are aggregated across seeds into
// DIR/metrics.json (mean / sd / per-seed values of every metric), plus
// DIR/timeseries_<seed>.csv and DIR/lives_<seed>.csv.
// It is the machine interface used by trainer agents (see
// docs/design/08_arena_e_allenatori.md): change data, run, read metrics.

#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "primeva/brain/ecosystem.hpp"
#include "primeva/json.hpp"

using namespace primeva;
using namespace primeva::brain;

namespace {

std::string root_dir() {
  for (const char* r : {".", "..", "../.."})
    if (std::filesystem::exists(std::string(r) + "/data/brain/techniques.json")) return r;
  return ".";
}

// ---- tiny JSON writer ------------------------------------------------------
class JW {
 public:
  JW& begin_obj() { sep(); s_ << '{'; first_.push_back(true); return *this; }
  JW& end_obj() { s_ << '}'; first_.pop_back(); return *this; }
  JW& begin_arr() { sep(); s_ << '['; first_.push_back(true); return *this; }
  JW& end_arr() { s_ << ']'; first_.pop_back(); return *this; }
  JW& key(const std::string& k) { sep(); s_ << '"' << k << "\":"; pending_key_ = true; return *this; }
  JW& num(double v) {
    sep();
    if (std::isfinite(v)) s_ << v; else s_ << "null";
    return *this;
  }
  JW& str(const std::string& v) { sep(); s_ << '"' << v << '"'; return *this; }
  JW& kv(const std::string& k, double v) { return key(k).num(v); }
  JW& kv(const std::string& k, const std::string& v) { return key(k).str(v); }
  std::string out() const { return s_.str(); }

 private:
  void sep() {
    if (pending_key_) { pending_key_ = false; return; }
    if (!first_.empty()) {
      if (!first_.back()) s_ << ',';
      first_.back() = false;
    }
  }
  std::ostringstream s_;
  std::vector<bool> first_;
  bool pending_key_ = false;
};

struct Scenario {
  json::Value doc;
  std::string name;
  int days = 20;
};

void apply_learning(LearningParams& lp, const json::Value& v) {
  lp.learning = v.has("learning") ? v["learning"].boolean(true) : lp.learning;
  lp.social = v.has("social") ? v["social"].boolean(true) : lp.social;
  lp.eta_mastery = static_cast<float>(v.get("eta_mastery", lp.eta_mastery));
  lp.eta_skill = static_cast<float>(v.get("eta_skill", lp.eta_skill));
  lp.alpha0 = static_cast<float>(v.get("alpha0", lp.alpha0));
  lp.beta_explore = static_cast<float>(v.get("beta_explore", lp.beta_explore));
  lp.temperature0 = static_cast<float>(v.get("temperature0", lp.temperature0));
  lp.switch_margin = static_cast<float>(v.get("switch_margin", lp.switch_margin));
  lp.fidelity = static_cast<float>(v.get("fidelity", lp.fidelity));
  lp.discovery_scale = static_cast<float>(v.get("discovery_scale", lp.discovery_scale));
  lp.owner_reward_weight = static_cast<float>(v.get("owner_reward_weight", lp.owner_reward_weight));
}

bool apply_overrides(TechniqueLibrary& lib, const json::Value& ov, std::string& err) {
  for (const auto& [id, o] : ov.obj()) {
    TechniqueDef* t = lib.find_mutable(id);
    if (!t) { err = "override of unknown technique " + id; return false; }
    t->base_weight = static_cast<float>(o.get("base_weight", t->base_weight));
    t->difficulty = static_cast<float>(o.get("difficulty", t->difficulty));
    t->risk = static_cast<float>(o.get("risk", t->risk));
    t->discover_p = static_cast<float>(o.get("discover_p", t->discover_p));
    t->min_tier = static_cast<int>(o.get("min_tier", t->min_tier));
    for (const auto& [axis, val] : o["instinct_gate"].obj())
      if (auto in = instinct_from_name(axis)) t->gate[static_cast<size_t>(*in)] = static_cast<float>(val.num());
  }
  return true;
}

// ---- one seed ---------------------------------------------------------------
std::string run_seed(const Scenario& sc, const std::vector<SpeciesProfile>& species, TechniqueLibrary lib, int seed,
                     const std::filesystem::path& out) {
  const json::Value& d = sc.doc;
  const auto t0 = std::chrono::steady_clock::now();
  EcoConfig cfg;
  cfg.seed = static_cast<uint64_t>(d.get("seed_base", 1000)) + static_cast<uint64_t>(seed) * 7919u;
  const json::Value& w = d["world"];
  cfg.size_m = w.get("size_m", cfg.size_m);
  cfg.water_points = static_cast<int>(w.get("water_points", cfg.water_points));
  cfg.regrow_per_s = w.get("regrow_per_s", cfg.regrow_per_s);
  cfg.vegetation_density = static_cast<float>(w.get("vegetation_density", cfg.vegetation_density));
  cfg.day_s = d.get("day_s", cfg.day_s);
  const json::Value& e = d["ecology"];
  cfg.reproduction = e.has("reproduction") ? e["reproduction"].boolean() : true;
  cfg.immigration = e["replace_dead"].boolean(false);
  cfg.immigrants_per_group_day = static_cast<float>(e.get("immigrants_per_group_day", 0.0));
  cfg.max_population_factor = static_cast<float>(e.get("max_population_factor", cfg.max_population_factor));
  cfg.dispersal_rate = static_cast<float>(e.get("dispersal_rate", cfg.dispersal_rate));
  cfg.kin_avoidance = e.has("kin_avoidance") ? e["kin_avoidance"].boolean() : true;
  cfg.trait_costs = e.has("trait_costs") ? e["trait_costs"].boolean() : true;
  cfg.mutation_rate = static_cast<float>(e.get("mutation_rate", cfg.mutation_rate));
  apply_learning(cfg.learn, d["learning"]);

  Ecosystem eco(cfg, species, lib);
  const double S = cfg.size_m;
  std::vector<std::pair<std::string, int>> groups;  // species, group id
  for (const auto& p : d["populations"].arr()) {
    const std::string sid = p.get_str("species");
    const int n = static_cast<int>(p.get("groups", 1)), size = static_cast<int>(p.get("size", 5));
    const double ring = p.get("ring_m", S * 0.25), phase = p.get("phase", 0.0);
    for (int g = 0; g < n; ++g) {
      const double ang = 6.283185307179586 * (g + phase) / std::max(1, n);
      const int gid = eco.add_group(sid, size, S / 2 + ring * std::cos(ang), S / 2 + ring * std::sin(ang));
      groups.push_back({sid, gid});
    }
  }
  for (const auto& o : d["owners"].arr()) {
    const std::string tr = o.get_str("trainer", "none");
    const Trainer trainer = tr == "capture" ? Trainer::CaptureTrainer : (tr == "hunt" ? Trainer::HuntTrainer : Trainer::None);
    const std::string sid = o.get_str("species");
    const int nth = static_cast<int>(o.get("group_index", 0));
    int count = 0, gid = -1;
    for (const auto& [s, g] : groups) if (s == sid && count++ == nth) gid = g;
    if (gid < 0) continue;
    const std::string cmd = o.get_str("command", "follow");
    Command c = Command::Follow;
    for (int k = 0; k < kCommandCount; ++k) if (command_name(static_cast<Command>(k)) == cmd) c = static_cast<Command>(k);
    double gx = S / 2, gz = S / 2;
    int m = 0;
    for (const auto& a : eco.agents()) if (a.group == gid) { gx += a.x; gz += a.z; ++m; }
    if (m) { gx = (gx - S / 2) / m; gz = (gz - S / 2) / m; }
    const uint32_t oid = eco.add_owner(gx, gz, trainer);
    eco.tame_group(gid, oid, c, static_cast<float>(o.get("initial_bond", 0.4)));
  }
  const std::string watched = d.get_str("watch", groups.empty() ? "" : groups.front().first);
  eco.watch_species(watched);

  // time series + life records
  std::ofstream ts(out / ("timeseries_" + std::to_string(seed) + ".csv"));
  ts << "day";
  std::vector<std::string> sp_ids;
  for (const auto& [s, g] : groups) if (std::find(sp_ids.begin(), sp_ids.end(), s) == sp_ids.end()) sp_ids.push_back(s);
  for (const auto& s : sp_ids) ts << ",pop_" << s;
  ts << ",kills,hunts,hunt_successes,births,juv_deaths,max_generation,heterozygosity,mean_load,mean_slots,fear,reflexes,immigrants,"
        "emigrants,inbred_births,bond_parent,bond_packmate,bond_mate,bond_owner,vertical,horizontal,oblique,from_owner";
  for (int t = 0; t < kTraitCount; ++t) ts << ",z_" << trait_name(static_cast<Trait>(t));
  for (size_t k = 0; k < lib.size(); ++k) ts << ",know_" << lib[k].id;
  ts << "\n";
  std::ofstream lives(out / ("lives_" + std::to_string(seed) + ".csv"));
  lives << "generation,age_days,offspring,offspring_matured,load";
  for (int t = 0; t < kTraitCount; ++t) lives << "," << trait_name(static_cast<Trait>(t));
  lives << "\n";

  std::map<std::string, int> extinct_day;
  std::map<std::string, double> pop_sum;
  double kills = 0, hunts = 0, succ = 0, births = 0, juv_deaths = 0, reflexes = 0, immigrants = 0, inbred = 0;
  std::array<double, 4> transm{};
  std::array<float, kTraitCount> z_first{}, z_last{};
  float het_first = 0, het_last = 0, load_last = 0, fear_last = 0, slots_last = 0;
  std::array<float, 5> bond_last{};
  uint32_t max_gen = 0;
  std::vector<LifeRecord> all_lives;
  std::vector<float> know_last(lib.size(), 0.f);
  int days_run = 0, half_kills_days = 0;
  double half_kills = 0;

  eco.run_days(sc.days, [&](const DayReport& r) {
    ++days_run;
    std::map<std::string, int> pop;
    for (const auto& a : eco.agents()) if (a.alive) ++pop[species[static_cast<size_t>(a.species)].id];
    ts << r.day;
    for (const auto& s : sp_ids) {
      ts << "," << pop[s];
      pop_sum[s] += pop[s];
      if (pop[s] == 0 && !extinct_day.count(s)) extinct_day[s] = r.day;
    }
    ts << "," << r.kills << "," << r.hunts << "," << r.hunt_successes << "," << r.births << "," << r.juvenile_deaths << ","
       << r.max_generation << "," << r.heterozygosity << "," << r.mean_load << "," << r.mean_slots << "," << r.mean_fear_learned << ","
       << r.reflexes << "," << r.immigrants << "," << r.emigrants << "," << r.inbred_births;
    for (int k : {0, 3, 2, 4}) ts << "," << r.mean_bond_by_kind[static_cast<size_t>(k)];
    for (int k = 0; k < 4; ++k) ts << "," << r.transmissions[static_cast<size_t>(k)];
    for (int t = 0; t < kTraitCount; ++t) ts << "," << r.trait_mean[static_cast<size_t>(t)];
    for (size_t k = 0; k < lib.size(); ++k)
      ts << "," << (r.watched_alive ? static_cast<double>(r.knowers[k]) / r.watched_alive : 0.0);
    ts << "\n";
    kills += r.kills; hunts += r.hunts; succ += r.hunt_successes; births += r.births; juv_deaths += r.juvenile_deaths;
    reflexes += r.reflexes; immigrants += r.immigrants; inbred += r.inbred_births;
    for (size_t k = 0; k < 4; ++k) transm[k] += r.transmissions[k];
    if (r.day > sc.days / 2) { half_kills += r.kills; ++half_kills_days; }
    if (r.watched_alive > 0) {
      if (days_run == 1) { z_first = r.trait_mean; het_first = r.heterozygosity; }
      z_last = r.trait_mean; het_last = r.heterozygosity; load_last = r.mean_load; fear_last = r.mean_fear_learned;
      slots_last = r.mean_slots; bond_last = r.mean_bond_by_kind;
      for (size_t k = 0; k < lib.size(); ++k) know_last[k] = static_cast<float>(r.knowers[k]) / r.watched_alive;
    }
    max_gen = std::max(max_gen, r.max_generation);
    for (const auto& l : r.lives) {
      all_lives.push_back(l);
      lives << l.generation << "," << l.age_days << "," << l.offspring << "," << l.offspring_matured << "," << l.load;
      for (float v : l.traits) lives << "," << v;
      lives << "\n";
    }
  });

  // Lande & Arnold standardised selection differentials: S = cov(w, z) / sd(z)
  // with relative fitness w = LRS / mean LRS over the dead of the watched species.
  std::array<double, kTraitCount> sel{};
  double mean_lrs = 0;
  for (const auto& l : all_lives) mean_lrs += l.offspring_matured;
  if (!all_lives.empty()) mean_lrs /= static_cast<double>(all_lives.size());
  if (all_lives.size() > 10 && mean_lrs > 0) {
    for (int t = 0; t < kTraitCount; ++t) {
      double mz = 0, mw = 0;
      for (const auto& l : all_lives) { mz += l.traits[static_cast<size_t>(t)]; mw += l.offspring_matured / mean_lrs; }
      mz /= static_cast<double>(all_lives.size());
      mw /= static_cast<double>(all_lives.size());
      double cov = 0, var = 0;
      for (const auto& l : all_lives) {
        const double dz = l.traits[static_cast<size_t>(t)] - mz, dw = l.offspring_matured / mean_lrs - mw;
        cov += dz * dw; var += dz * dz;
      }
      sel[static_cast<size_t>(t)] = var > 0 ? cov / std::sqrt(var * static_cast<double>(all_lives.size())) : 0.0;
    }
  }

  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  JW j;
  j.begin_obj();
  j.kv("seed", seed).kv("days", days_run).kv("wall_seconds", wall).kv("sim_days_per_second", days_run / std::max(1e-6, wall));
  j.key("population_mean").begin_obj();
  for (const auto& s : sp_ids) j.kv(s, pop_sum[s] / std::max(1, days_run));
  j.end_obj();
  j.key("extinct_day").begin_obj();
  for (const auto& s : sp_ids) j.kv(s, extinct_day.count(s) ? extinct_day[s] : -1);
  j.end_obj();
  j.key("watched").begin_obj();
  j.kv("species", watched).kv("kills_per_day", kills / std::max(1, days_run))
      .kv("kills_per_day_second_half", half_kills / std::max(1, half_kills_days))
      .kv("hunt_success", hunts > 0 ? succ / hunts : 0.0).kv("births", births).kv("juvenile_deaths", juv_deaths)
      .kv("juvenile_survival", births > 0 ? 1.0 - juv_deaths / births : 0.0).kv("max_generation", max_gen)
      .kv("pain_reflexes", reflexes).kv("immigrants", immigrants).kv("inbred_births", inbred)
      .kv("heterozygosity_start", het_first).kv("heterozygosity_end", het_last).kv("genetic_load_end", load_last)
      .kv("learned_fear_end", fear_last).kv("attention_slots_end", slots_last).kv("lives_recorded", static_cast<double>(all_lives.size()))
      .kv("mean_lifetime_reproductive_success", mean_lrs);
  j.end_obj();  // watched
  j.key("transmissions").begin_obj().kv("vertical", transm[0]).kv("horizontal", transm[1]).kv("oblique", transm[2]).kv("from_owner", transm[3]).end_obj();
  j.key("bonds_end").begin_obj().kv("parent", bond_last[0]).kv("offspring", bond_last[1]).kv("mate", bond_last[2]).kv("packmate", bond_last[3]).kv("owner", bond_last[4]).end_obj();
  j.key("knowledge_end").begin_obj();
  for (size_t k = 0; k < lib.size(); ++k) j.kv(lib[k].id, know_last[k]);
  j.end_obj();
  j.key("evolution").begin_obj();
  for (int t = 0; t < kTraitCount; ++t) {
    const auto& spec = trait_spec(static_cast<Trait>(t));
    j.key(std::string(trait_name(static_cast<Trait>(t)))).begin_obj()
        .kv("start", z_first[static_cast<size_t>(t)]).kv("end", z_last[static_cast<size_t>(t)])
        .kv("response_in_genetic_sd", (z_last[static_cast<size_t>(t)] - z_first[static_cast<size_t>(t)]) / spec.sd_genetic)
        .kv("selection_differential", sel[static_cast<size_t>(t)]).end_obj();
  }
  j.end_obj();  // evolution
  j.end_obj();  // root
  return j.out();
}

// ---- aggregation across seeds (generic over the per-seed JSON structure) -----
void aggregate(JW& j, const std::vector<const json::Value*>& vals) {
  const json::Value& first = *vals.front();
  if (first.is_object()) {
    j.begin_obj();
    for (const auto& [k, v] : first.obj()) {
      std::vector<const json::Value*> sub;
      for (const auto* x : vals) sub.push_back(&(*x)[k]);
      j.key(k);
      aggregate(j, sub);
    }
    j.end_obj();
  } else if (first.is_number()) {
    double m = 0;
    for (const auto* x : vals) m += x->num();
    m /= static_cast<double>(vals.size());
    double var = 0;
    for (const auto* x : vals) var += (x->num() - m) * (x->num() - m);
    const double sd = vals.size() > 1 ? std::sqrt(var / static_cast<double>(vals.size() - 1)) : 0.0;
    j.begin_obj().kv("mean", m).kv("sd", sd).key("seeds").begin_arr();
    for (const auto* x : vals) j.num(x->num());
    j.end_arr().end_obj();
  } else if (first.is_string()) {
    j.str(first.str());
  } else {
    j.num(std::nan(""));
  }
}

int cmd_run(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: primeva_arena run <scenario.json> [--seeds N] [--jobs K] [--days D] [--out DIR]\n"); return 2; }
  std::map<std::string, std::string> opt;
  for (int i = 3; i + 1 < argc; i += 2) opt[std::string(argv[i]).substr(2)] = argv[i + 1];
  json::ParseError pe;
  auto doc = json::parse_file(argv[2], &pe);
  if (!doc) { std::fprintf(stderr, "scenario: %s (line %d)\n", pe.message.c_str(), pe.line); return 2; }
  Scenario sc;
  sc.doc = *doc;
  sc.name = doc->get_str("name", std::filesystem::path(argv[2]).stem().string());
  sc.days = opt.count("days") ? std::atoi(opt["days"].c_str()) : static_cast<int>(doc->get("days", 20));
  const int seeds = opt.count("seeds") ? std::atoi(opt["seeds"].c_str()) : static_cast<int>(doc->get("seeds", 3));
  const int jobs = std::max(1, opt.count("jobs") ? std::atoi(opt["jobs"].c_str()) : 3);
  const std::filesystem::path out = opt.count("out") ? opt["out"] : (root_dir() + "/out/arena/" + sc.name);
  std::filesystem::create_directories(out);

  std::vector<SpeciesProfile> species;
  TechniqueLibrary lib;
  std::string err;
  const std::string r = root_dir();
  if (!load_species(r + "/data/creatures/creatures.json", species, &err) || !lib.load(r + "/data/brain/techniques.json", &err) ||
      !apply_overrides(lib, (*doc)["technique_overrides"], err)) {
    std::fprintf(stderr, "data: %s\n", err.c_str());
    return 2;
  }
  // species overrides (e.g. clutch, maturation) for ecology experiments
  for (const auto& [sid, o] : (*doc)["species_overrides"].obj())
    for (auto& s : species)
      if (s.id == sid) {
        s.bonds.clutch = static_cast<int>(o.get("clutch", s.bonds.clutch));
        s.bonds.maturation_days = static_cast<float>(o.get("maturation_days", s.bonds.maturation_days));
        s.bonds.parental_care = static_cast<float>(o.get("parental_care", s.bonds.parental_care));
      }

  const auto t0 = std::chrono::steady_clock::now();
  std::printf("arena '%s': %d seeds x %d days, %d parallel jobs -> %s\n", sc.name.c_str(), seeds, sc.days, jobs, out.string().c_str());
  std::fflush(stdout);
  int running = 0, next = 1, failed = 0;
  while (next <= seeds || running > 0) {
    while (running < jobs && next <= seeds) {
      const int seed = next++;
      const pid_t pid = fork();
      if (pid == 0) {
        const std::string js = run_seed(sc, species, lib, seed, out);
        std::ofstream(out / ("seed_" + std::to_string(seed) + ".json")) << js;
        std::_Exit(0);
      }
      if (pid < 0) { std::fprintf(stderr, "fork failed\n"); return 1; }
      ++running;
    }
    int status = 0;
    if (wait(&status) > 0) {
      --running;
      if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) ++failed;
    }
  }
  std::vector<json::Value> per;
  for (int s = 1; s <= seeds; ++s) {
    auto v = json::parse_file((out / ("seed_" + std::to_string(s) + ".json")).string(), &pe);
    if (v) per.push_back(*v); else ++failed;
  }
  if (per.empty()) { std::fprintf(stderr, "all seeds failed\n"); return 1; }
  std::vector<const json::Value*> ptrs;
  for (const auto& v : per) ptrs.push_back(&v);
  JW j;
  j.begin_obj().kv("scenario", sc.name).kv("seeds", static_cast<double>(per.size())).kv("failed_seeds", failed).key("metrics");
  aggregate(j, ptrs);
  j.end_obj();
  std::ofstream(out / "metrics.json") << j.out();

  // human summary
  const json::Value& m0 = per.front();
  auto mean_of = [&](auto getter) {
    double s = 0;
    for (const auto& v : per) s += getter(v);
    return s / static_cast<double>(per.size());
  };
  std::printf("done in %.1f s (%zu seeds ok, %d failed)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              per.size(), failed);
  for (const auto& [sid, v] : m0["population_mean"].obj()) {
    int ext = 0;
    for (const auto& p : per) ext += p["extinct_day"][sid].num() >= 0 ? 1 : 0;
    std::printf("  %-12s mean pop %6.1f   extinct in %d/%zu seeds\n", sid.c_str(), mean_of([&](const json::Value& p) { return p["population_mean"][sid].num(); }),
                ext, per.size());
  }
  const char* keys[] = {"kills_per_day_second_half", "hunt_success", "births", "juvenile_survival", "max_generation",
                        "heterozygosity_end", "genetic_load_end", "learned_fear_end", "attention_slots_end", "mean_lifetime_reproductive_success"};
  for (const char* k : keys)
    std::printf("  %-36s %8.3f\n", k, mean_of([&](const json::Value& p) { return p["watched"][k].num(); }));
  std::printf("  strongest selection (mean standardised differential):\n");
  std::vector<std::pair<double, std::string>> sel;
  for (const auto& [t, v] : m0["evolution"].obj())
    sel.push_back({mean_of([&](const json::Value& p) { return p["evolution"][t]["selection_differential"].num(); }), t});
  std::sort(sel.begin(), sel.end(), [](auto& a, auto& b) { return std::abs(a.first) > std::abs(b.first); });
  for (size_t k = 0; k < std::min<size_t>(5, sel.size()); ++k) {
    const double resp = mean_of([&](const json::Value& p) { return p["evolution"][sel[k].second]["response_in_genetic_sd"].num(); });
    std::printf("    %-18s S=%+.3f  response %+.2f genetic SD\n", sel[k].second.c_str(), sel[k].first, resp);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "run") return cmd_run(argc, argv);
  std::fprintf(stderr, "usage: primeva_arena run <scenario.json> [--seeds N] [--jobs K] [--days D] [--out DIR]\n");
  return 2;
}
