// Flies the rockets of a leg from one thing that Python has to deal with to the next.
//
// This is what the loop around sim/adaptive.py does, for vectors of rockets with a clock of their own in every lane. The
// equations are not here: they are the functions in Leg, which are recorded from the Python code (dynamics/compiled.py). It
// is compiled behind the head of all native code there, from which V, I, W, EACH, splat and share come. sim/native.py fills
// the structures and calls fly().
//
// A lane does the same whatever is in the others, and rockets are handed to lanes and threads as these become free. So the
// result does not depend on the number of threads or on who else flies.

#include <atomic>
#include <chrono>
#include <limits>

typedef std::chrono::steady_clock Clock;

struct Function {
  Block* block;                         // null where there is no such function
  const void* const* data;
  void operator()(const V* in, V* out) const { block(data, in, out); }
};

struct Leg {                            // what the rockets have in common
  Function plant;                       // t, x, held: everything the plant says, the state derivative first
  Function stride;                      // t, x, k1, stop, wanted, last ratio, active, rtol, atol, dt_max, held: results of adaptive._attempt, then what the plant says at the end of the step
  Function ahead;                       // t, x, context: just after t, the next stop, all stops
  Function events;                      // t, x, context: values of the event functions
  Function calm;                        // these at the start, inside and at the end of a step: 1 if none can have touched zero
  Function dense;                       // share of a step, t, h, x at its start and end, r2, r3, r4: time and state there
  Function observe;                     // t, x, context: what is recorded besides the state
  Function tick;                        // t, x, context, what the plant says, random numbers: 1 if Python has to look at the result, the new context
  const double* inside;                 // shares of a step at which the event functions are evaluated, evenly spaced
  const int8_t *rising, *falling;       // for each event, whether it is fired by crossings in this direction
  const int8_t* terminal;               // for each event, whether it ends the row
  const int8_t* kind;                   // for each stop, see Kind
  const int32_t* noted;                 // for each stop, the place in the context that becomes 1 when it has been passed here
  double period;                        // s between samples
  double event_width;                   // s, of the final bracket around an event
  int32_t states, held, context, said, observed, draws, watched, stops, inner;      // widths; ``held`` is the first part of the context
};

enum Kind : int8_t { FOR_PYTHON, QUIET, MARKED, TICK };         // a marked stop leaves a sample

struct Flights {                        // a line for every rocket
  real *t, *x, *context, *k1, *values, *wanted, *last_ratio, *steps, *tries, *taken;    // taken: samples so far
  const real *t_end, *rtol, *atol, *dt_max, *first;                                     // first: time of the first sample
  const real* const* numbers;           // random numbers for the coming ticks
  const int64_t* ticks;                 // how many of these are covered
  const int8_t* active;
  int8_t *stale, *landed, *hit, *fired, *ended, *odd;                                   // see adaptive._Run and adaptive.Landing
  int64_t rows;
};

struct Log {                            // samples taken by one thread
  std::vector<int64_t> row, index;      // index is -1 for a marked stop
  std::vector<real> t, x, seen;
};

static inline bool any(I mask) { integer m = 0; EACH m |= mask[l]; return m; }
static inline void copy(const V* from, int n, V* to) { for (int i = 0; i < n; ++i) to[i] = from[i]; }
static inline void take(I mask, const V* from, int n, V* to) { for (int i = 0; i < n; ++i) to[i] = mask ? from[i] : to[i]; }

class Pilot {                           // one thread
 public:
  Pilot(const Leg& leg, const Flights& all, std::atomic<int64_t>& next, Clock::time_point deadline, Log& log)
      : leg(leg), all(all), next(next), deadline(deadline), log(log), n(leg.states), c(leg.context), e(leg.watched), lines(1 + n + c + n + e + SCALARS) {
    const int step = 5 + 5 * n + 3 + leg.inner * n, sizes[] = {
      lines, 1 + n + c + leg.said + leg.draws, 2 * n + 9 + leg.held, step + 6 * n + leg.said + n, 5 * n + 3, 5 * n + 3, 1 + n, (leg.inner + 2) * e, e, 1, n,
      2 + leg.stops, leg.stops, 1 + c, leg.observed};
    V** const places[] = {&now, &then, &in, &out, &dense, &probe, &spot, &g, &after, &quiet, &landing, &ahead, &hits, &ticked, &seen};
    int64_t total = 0;
    for (int size : sizes) total += size + 1;
    room.reset(new V[total]());
    V* at = room.get();
    for (size_t k = 0; k < sizeof(sizes) / sizeof(*sizes); ++k) { *places[k] = at; at += sizes[k] + 1; }
    x = now + 1; context = x + n; k1 = context + c; values = k1 + n; scalar = values + e;
    there = then + 1 + n;
    EACH row[l] = -1;
  }

  void fly() {
    for (;;) {
      if (Clock::now() > deadline) { EACH if (row[l] >= 0) hand_back(l); return; }
      if (!fill()) return;
      step();
    }
  }

 private:
  const Leg& leg;
  const Flights& all;
  std::atomic<int64_t>& next;
  const Clock::time_point deadline;
  Log& log;
  const int n, c, e, lines;

  enum { WANTED, RATIO, T_END, RTOL, ATOL, DT_MAX, FIRST, TAKEN, STEPS, TRIES, STALE, SCALARS };
  std::unique_ptr<V[]> room;
  V *now, *x, *context, *k1, *values, *scalar;      // the state of the lanes: t, x, context, k1, values, scalars, one after the other
  V *then, *there;                                  // t, x, context at another instant, followed by the other inputs of a tick
  V *in, *out, *dense, *probe, *spot, *g, *after, *quiet, *landing, *ahead, *hits, *ticked, *seen;
  int64_t row[W], ticks[W];                         // row is -1 in a lane without a rocket of its own
  const real* numbers[W];
  I mine;                                           // lanes with a rocket of their own

  // -- lanes and rows --

  // Gives free lanes the next rockets. When there are no more, a free lane shadows another one, which costs nothing where a function
  // notices that all lanes are equal. False if there is nothing left to fly.
  bool fill() {
    int busy = -1;
    bool changed = false;
    EACH {
      if (row[l] >= 0 && leg.tick.block && ticks[l] == 0) hand_back(l);
      while (row[l] < 0 && next.load(std::memory_order_relaxed) < all.rows) {
        const int64_t r = next++;
        if (r < all.rows && all.active[r]) { board(l, r); changed = true; }
      }
      changed |= row[l] < 0;
      if (row[l] >= 0) busy = l;
    }
    if (busy < 0) return false;
    if (changed) EACH {
      mine[l] = row[l] >= 0 ? -1 : 0;
      if (row[l] >= 0) continue;
      for (int i = 0; i < lines; ++i) now[i][l] = now[i][busy];
      ticks[l] = ticks[busy]; numbers[l] = numbers[busy];
    }
    if (changed) copy(context, c, there);
    return true;
  }

  // Calls move(row array, width, lanes) for everything that is the same in a lane and in a row.
  template <class Move> void every_line(Move move) {
    move(all.t, 1, now); move(all.x, n, x); move(all.context, c, context); move(all.k1, n, k1); move(all.values, e, values);
    real* const scalars[] = {all.wanted, all.last_ratio, nullptr, nullptr, nullptr, nullptr, nullptr, all.taken, all.steps, all.tries};
    for (int k = 0; k < STALE; ++k) if (scalars[k]) move(scalars[k], 1, scalar + k);
  }
  void board(int l, int64_t r) {
    row[l] = r;
    every_line([&](const real* rows, int width, V* lanes) { for (int i = 0; i < width; ++i) lanes[i][l] = rows[r * width + i]; });
    scalar[T_END][l] = all.t_end[r]; scalar[RTOL][l] = all.rtol[r]; scalar[ATOL][l] = all.atol[r]; scalar[DT_MAX][l] = all.dt_max[r];
    scalar[FIRST][l] = all.first[r]; scalar[STALE][l] = all.stale[r];
    ticks[l] = all.ticks[r]; numbers[l] = all.numbers[r];
  }
  void hand_back(int l) {
    const int64_t r = row[l];
    every_line([&](real* rows, int width, const V* lanes) { for (int i = 0; i < width; ++i) rows[r * width + i] = lanes[i][l]; });
    all.stale[r] = scalar[STALE][l] > 0;
    row[l] = -1;
    mine[l] = 0;
  }

  // -- a step --

  void step() {
    leg.ahead(now, ahead);
    const V t = now[0], just_after = ahead[0], stop = min(scalar[T_END], ahead[1]);
    if (any(scalar[STALE] > 0)) {
      then[0] = just_after;
      copy(x, n, then + 1);
      leg.plant(then, out);
      take(scalar[STALE] > 0, out, n, k1);
      scalar[STALE] = V{};
    }
    V* p = in;
    *p++ = t; copy(x, n, p); p += n; copy(k1, n, p); p += n;
    for (const V v : {stop, scalar[WANTED], scalar[RATIO], splat(1), scalar[RTOL], scalar[ATOL], scalar[DT_MAX]}) *p++ = v;
    copy(context, leg.held, p);
    leg.stride(in, out);
    const V h = out[0], end = out[1], before_end = out[2], slack = out[3], *const y = out + 5, *const last = y + n, *const bend = last + n;
    const V *const verdict = bend + 3 * n, *const inside = verdict + 3, *const said = inside + leg.inner * n;
    const I good = verdict[0] <= 1, reaches = out[4] > (real)0.5;

    // Where no step is small enough, the next one is taken in Python, which finds out why.
    const I hopeless = ~good & (verdict[1] < 4 * (just_after - t)) & mine;
    if (any(hopeless)) EACH if (hopeless[l]) give_up(l);
    if (!any(good & mine)) { count_step(I{}, verdict); return; }

    dense[1] = t; dense[2] = h;
    copy(x, n, dense + 3); copy(y, n, dense + 3 + n); copy(bend, 3 * n, dense + 3 + 2 * n);
    copy(values, e, g);
    for (int k = 0; k < leg.inner; ++k) look(t + splat(leg.inside[k]) * h, inside + k * n, g + (k + 1) * e);
    V* const at_end = g + (leg.inner + 1) * e;
    look(before_end, y, at_end);
    leg.calm(g, quiet);

    V share = splat(1);
    int8_t fired[W][64] = {};
    I hit = {}, over = {};
    if (const I restless = good & (quiet[0] < (real)0.5) & mine; any(restless)) EACH if (restless[l]) {
      if (!locate(l, slack[l], share, fired[l])) { give_up(l); continue; }
      for (int i = 0; i < e; ++i) if (fired[l][i]) { hit[l] = -1; if (leg.terminal[i]) over[l] = -1; }
    }
    V arrival = end;
    copy(y, n, landing);
    const I whole = share >= 1;
    if (any(~whole)) {
      dense[0] = share;
      leg.dense(dense, spot);
      arrival = whole ? arrival : spot[0];
      take(~whole, spot + 1, n, landing);
    }
    over = good & (over | (arrival >= scalar[T_END] - slack));
    if (leg.period > 0) sample(t, h, over ? arrival + slack : arrival - slack, good & mine);

    now[0] = good ? arrival : t;
    take(good, landing, n, x);
    take(good, last, n, k1);
    take(good, at_end, e, values);
    count_step(good, verdict);
    const I stopped = good & whole & reaches & ~over;
    if (any(stopped | hit | over)) arrive(stopped, hit, over, fired, just_after, arrival + slack, said);
  }

  void look(V t, const V* x, V* values) { then[0] = t; copy(x, n, then + 1); leg.events(then, values); }

  void count_step(I good, const V* verdict) {
    scalar[WANTED] = verdict[1]; scalar[RATIO] = verdict[2];
    scalar[TRIES] += splat(1); scalar[STEPS] += good ? splat(1) : V{};
  }

  void give_up(int l) { all.odd[row[l]] = 1; hand_back(l); }

  // Deals with stops, events and the end of rows, or hands them back to Python.
  void arrive(I stopped, I hit, I over, const int8_t (&fired)[W][64], V just_after, V until, const V* said) {
    I python = {}, ticking = {}, marking = {};
    const V* const stops = ahead + 2;
    for (int k = 0; k < leg.stops; ++k) {
      const I here = stopped & (stops[k] > just_after) & (stops[k] <= until);
      hits[k] = (V)here;
      (leg.kind[k] == FOR_PYTHON ? python : leg.kind[k] == TICK ? ticking : marking) |= leg.kind[k] == QUIET ? I{} : here;
    }
    python |= hit | over;
    if (any(python & mine)) EACH if (python[l] && row[l] >= 0) {
      const int64_t r = row[l];
      all.landed[r] = stopped[l] != 0; all.ended[r] = over[l] != 0;
      for (int k = 0; k < leg.stops; ++k) all.hit[r * leg.stops + k] = ((I)hits[k])[l] != 0;
      for (int i = 0; i < e; ++i) all.fired[r * e + i] = fired[l][i];
      hand_back(l);
    }
    const I on = stopped & ~python;
    if (!any(on & mine)) return;

    if (ticking &= on; any(ticking)) {
      copy(now, 1 + n, then);
      copy(said, leg.said, there + c);
      for (int d = 0; d < leg.draws; ++d) EACH there[c + leg.said + d][l] = numbers[l][d];
      leg.tick(then, ticked);
      take(ticking, ticked + 1, c, context);
      EACH if (ticking[l]) { numbers[l] += leg.draws; --ticks[l]; }
    }
    for (int k = 0; k < leg.stops; ++k)
      if (leg.noted[k] >= 0) context[leg.noted[k]] = (I)hits[k] & on ? splat(1) : context[leg.noted[k]];
    copy(context, c, there);
    if (marking &= on & mine; any(marking)) {
      leg.observe(now, seen);
      EACH if (marking[l]) record(l, -1, now[0][l], x);
    }
    scalar[STALE] = on ? splat(1) : scalar[STALE];
    if (any(ticking)) if (const I called = ticking & (ticked[0] > (real)0.5) & mine; any(called)) EACH if (called[l]) { all.landed[row[l]] = 1; hand_back(l); }

    // The event functions may jump here. If one jumps across zero, that is a crossing, too.
    leg.ahead(now, ahead);
    look(ahead[0], x, after);
    I jumped = {};
    for (int i = 0; i < e; ++i) {
      const I rise = leg.rising[i] ? (values[i] < 0) & (after[i] >= 0) : I{}, fall = leg.falling[i] ? (values[i] > 0) & (after[i] <= 0) : I{};
      hits[0] = (V)((rise | fall) & on & mine);
      jumped |= (I)hits[0];
      if (any((I)hits[0])) EACH if (((I)hits[0])[l]) all.fired[row[l] * e + i] = 1;
    }
    take(on, after, e, values);
    if (any(jumped)) EACH if (jumped[l]) hand_back(l);
  }

  // -- samples --

  // Records the instants of the uniform grid before ``until`` in the lanes ``wanted``.
  void sample(V t, V h, V until, I wanted) {
    for (;;) {
      const V at = scalar[FIRST] + scalar[TAKEN] * splat(leg.period);
      const I due = wanted & (at < until);
      if (!any(due)) return;
      dense[0] = due ? min(max((at - t) / h, V{}), splat(1)) : V{};
      leg.dense(dense, spot);
      then[0] = at;
      copy(spot + 1, n, then + 1);
      leg.observe(then, seen);
      EACH if (due[l]) record(l, scalar[TAKEN][l], at[l], spot + 1);
      scalar[TAKEN] += due ? splat(1) : V{};
    }
  }

  void record(int l, int64_t index, real t, const V* state) {
    log.row.push_back(row[l]); log.index.push_back(index); log.t.push_back(t);
    for (int i = 0; i < n; ++i) log.x.push_back(state[i][l]);
    for (int i = 0; i < leg.observed; ++i) log.seen.push_back(seen[i][l]);
  }

  // -- events --

  // The first event in the step of one lane: what adaptive._EventWatch.locate does for a row. Sets the share of the step at which it
  // happens and what fires there. False if a function rests at zero, for which there is an error message in Python.
  bool locate(int l, real slack, V& share, int8_t (&fired)[64]) {
    for (int i = 0; i < e; ++i) if (g[i][l] == 0 && g[(leg.inner + 1) * e + i][l] == 0) return false;
    for (int i = 0; i < 5 * n + 3; ++i) probe[i] = splat(dense[i][l]);
    std::unique_ptr<V[]> kept(new V[c]);
    copy(there, c, kept.get());
    for (int i = 0; i < c; ++i) there[i] = splat(context[i][l]);
    const auto value = [&](int i, real at) { probe[0] = splat(at); leg.dense(probe, spot); look(spot[0], spot + 1, after); return after[i][0]; };

    const real width = std::max(slack, (real)leg.event_width) / dense[2][l], never = std::numeric_limits<real>::infinity();
    std::vector<real> at(e, never);
    real first = never;
    for (int i = 0; i < e; ++i) {
      std::vector<real> node, v;
      for (int k = 0; k < leg.inner + 2; ++k) {
        node.push_back(k == 0 ? 0 : k <= leg.inner ? leg.inside[k - 1] : 1);
        v.push_back(g[k * e + i][l]);
      }
      for (int k = 1; k <= leg.inner; ++k) {        // one more node where a parabola through three values dips through zero and back
        const real slope = (real)0.5 * (v[k + 1] - v[k - 1]), offset = -slope / (v[k - 1] - 2 * v[k] + v[k + 1]);
        if (v[k - 1] * v[k] >= 0 && v[k] * v[k + 1] >= 0 && v[k] * (v[k] + (real)0.5 * slope * offset) < 0 && std::abs(offset) < 1) {
          const real vertex = node[k] + offset * (real)leg.inside[0];
          const int place = vertex < node[k] ? k : k + 1;
          v.insert(v.begin() + place, value(i, vertex));
          node.insert(node.begin() + place, vertex);
          break;
        }
      }
      for (size_t k = 0; k + 1 < v.size(); ++k) {
        const bool rises = leg.rising[i] && v[k] < 0 && v[k + 1] >= 0, falls = leg.falling[i] && v[k] > 0 && v[k + 1] <= 0;
        if (!rises && !falls) continue;
        real low = node[k], high = node[k + 1];
        while (high - low > width) {
          const real middle = (real)0.5 * (low + high), there = value(i, middle);
          (rises ? there >= 0 : there <= 0) ? high = middle : low = middle;
        }
        at[i] = high;
        first = std::min(first, high);
        break;
      }
    }
    copy(kept.get(), c, there);
    real latest = 0;
    for (int i = 0; i < e; ++i) if (at[i] < never && at[i] <= first + width) { fired[i] = 1; latest = std::max(latest, at[i]); }
    if (first < never && latest < 1 - width) share[l] = latest;
    return true;
  }
};

// Moves every active row until Python has to see it or ``patience`` seconds have passed. Returns what was recorded, for ``collect``.
extern "C" std::vector<Log>* fly(const Leg* leg, const Flights* flights, int threads, double patience) {
  const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(patience));
  std::atomic<int64_t> next(0);
  auto* const logs = new std::vector<Log>(threads);
  share(threads, [&](int k) { Pilot(*leg, *flights, next, deadline, (*logs)[k]).fly(); });
  return logs;
}

extern "C" int64_t recorded(const std::vector<Log>* logs) {
  int64_t total = 0;
  for (const Log& log : *logs) total += log.row.size();
  return total;
}

// Copies the records into arrays with ``recorded`` lines and forgets them.
extern "C" void collect(std::vector<Log>* logs, int64_t* row, int64_t* index, real* t, real* x, real* seen) {
  for (const Log& log : *logs) {
    row = std::copy(log.row.begin(), log.row.end(), row);
    index = std::copy(log.index.begin(), log.index.end(), index);
    t = std::copy(log.t.begin(), log.t.end(), t);
    x = std::copy(log.x.begin(), log.x.end(), x);
    seen = std::copy(log.seen.begin(), log.seen.end(), seen);
  }
  delete logs;
}

extern "C" const int64_t sizes[] = {sizeof(Leg), sizeof(Flights)};      // sim/native.py has the same structures
