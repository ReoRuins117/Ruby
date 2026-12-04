// search.cpp - see search.h
//
// Each thread runs its own iterative deepening search of the same position ("Lazy SMP"). They
// share only the hash table, so what one thread finds steers the others. The first thread
// manages time and prints the results.
#include "search.h"
#include "nnue.h"
#include "syzygy.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace search {

std::atomic<bool> stopRequested{false};
std::atomic<bool> pondering{false};

static std::atomic<bool> stopAll{false};
static std::atomic<int64_t> clockStart{0};            // when the time limits started counting
static Limits limit;
static int rootSide = WHITE;                          // the side the engine is playing this search

static int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int64_t elapsedMs() { return nowMs() - clockStart.load(std::memory_order_relaxed); }

// Our clock starts now, but the time already spent pondering counts for something: credit up to
// half the normal budget, so a long ponder answers quickly while the hard limit still leaves room.
void ponderHit() {
    int64_t now = nowMs(), pondered = now - clockStart.load();
    int64_t credit = limit.softMs > 0 ? std::min(pondered, limit.softMs / 2) : 0;
    clockStart = now - credit;
    pondering = false;
}

// ---------------------------------------------------------------- transposition table
enum { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };
const int EVAL_NONE = 32001;

struct TTData {
    Move move;
    int score, eval, depth, bound, gen;
    bool pv;                                              // the position has been on a principal variation
};

// An entry is stored as two 64-bit words, the first being the key mixed with the second. A slot
// half-written by another thread then simply fails to match, instead of giving a wrong answer.
struct TTSlot {
    std::atomic<uint64_t> check{0}, data{0};
};
struct TTBucket {
    TTSlot slot[2];
};

static std::unique_ptr<TTBucket[]> table;
static size_t tableSize = 0;
static uint8_t generation = 0;

static uint64_t pack(Move m, int score, int eval, int depth, int bound, bool pv) {
    return uint64_t(m) | uint64_t(uint16_t(int16_t(score))) << 16 | uint64_t(uint16_t(int16_t(eval))) << 32
         | uint64_t(uint8_t(depth)) << 48 | uint64_t(bound) << 56 | uint64_t(generation & 31) << 58 | uint64_t(pv) << 63;
}

static TTData unpack(uint64_t d) {
    return {Move(d & 0xFFFF), int16_t(d >> 16), int16_t(d >> 32), int((d >> 48) & 0xFF), int((d >> 56) & 3),
            int((d >> 58) & 31), bool(d >> 63)};
}

static TTBucket& bucketFor(uint64_t key) {
    return table[size_t((unsigned __int128)key * tableSize >> 64)];
}

static bool ttProbe(uint64_t key, TTData& out) {
    for (TTSlot& s : bucketFor(key).slot) {
        uint64_t d = s.data.load(std::memory_order_relaxed), c = s.check.load(std::memory_order_relaxed);
        if ((c ^ d) == key && d) { out = unpack(d); return true; }
    }
    return false;
}

static void ttStore(uint64_t key, Move m, int score, int eval, int depth, int bound, bool pv = false) {
    depth = std::clamp(depth, 0, 255);
    TTBucket& b = bucketFor(key);
    TTSlot* target = nullptr;
    int worst = INT_MAX;
    for (TTSlot& s : b.slot) {
        uint64_t d = s.data.load(std::memory_order_relaxed), c = s.check.load(std::memory_order_relaxed);
        TTData old = unpack(d);
        if ((c ^ d) == key && d) {
            // Keep a much deeper result for this position unless the new one is exact.
            if (bound != BOUND_EXACT && depth + 3 < old.depth && old.gen == (generation & 31)) return;
            if (m == NO_MOVE) m = old.move;
            if (eval == EVAL_NONE) eval = old.eval;
            target = &s;
            break;
        }
        int value = d ? old.depth - 8 * ((generation - old.gen) & 31) : INT_MIN;   // replace old, shallow ones
        if (value < worst) { worst = value; target = &s; }
    }
    uint64_t d = pack(m, score, eval, depth, bound, pv);
    target->data.store(d, std::memory_order_relaxed);
    target->check.store(key ^ d, std::memory_order_relaxed);
}

void setHashMb(int megabytes) {
    tableSize = std::max<size_t>(size_t(std::max(megabytes, 1)) * 1024 * 1024 / sizeof(TTBucket), 1);
    table.reset(new TTBucket[tableSize]);
}

static int hashFull() {                                   // per mille of the table used this search
    int used = 0;
    for (size_t i = 0; i < 500 && i < tableSize; i++)
        for (TTSlot& s : table[i].slot) {
            uint64_t d = s.data.load(std::memory_order_relaxed);
            used += d && unpack(d).gen == (generation & 31);
        }
    return used;
}

// Mate and tablebase scores count from the root, so they're stored relative to the node instead.
static int scoreToTable(int score, int ply) {
    if (score >= TB_BOUND) return score + ply;
    if (score <= -TB_BOUND) return score - ply;
    return score;
}

static int scoreFromTable(int score, int ply) {
    if (score >= TB_BOUND) return score - ply;
    if (score <= -TB_BOUND) return score + ply;
    return score;
}

// ---------------------------------------------------------------- tuning numbers
// The search's margins and reductions. Each one is also a UCI spin option of the same name, so a
// tuner (SPSA) can adjust them between games; "tunables" prints them in a tuner-friendly list.
//   name, default, min, max, step (the size of change SPSA starts with)
// The defaults come from an SPSA run of 6,000 game pairs at 8+0.08 (November 2026).
#define RUBY_TUNABLES(X)                                                                     \
    X(QsFutility,    157,    0,   400,  20)  /* qsearch: skip captures this far below alpha */ \
    X(RazorBase,     194,    0,   600,  30)  /* razoring margin: base + mul * depth */         \
    X(RazorMul,      253,   50,   600,  30)                                                    \
    X(RfpDepth,        8,    3,    14,   1)  /* reverse futility: deepest depth used */       \
    X(RfpMargin,      73,   30,   200,   8)  /* reverse futility: margin per ply */           \
    X(NmpBase,         5,    2,     6,   1)  /* null move: R = base + depth / div + ... */    \
    X(NmpDepthDiv,     4,    2,     6,   1)                                                    \
    X(NmpEvalDiv,    195,   80,   400,  20)  /* null move: one more ply per this above beta */ \
    X(ProbcutMargin, 200,   80,   400,  20)                                                    \
    X(LmpBase,         4,    1,     8,   1)  /* late move pruning after (base + depth^2) */    \
    X(FutBase,       102,    0,   300,  15)  /* futility margin: base + mul * lmrDepth */      \
    X(FutMul,        121,   40,   250,  12)                                                    \
    X(HistPrune,    3022, 1000,  8000, 300)  /* history pruning below -this * depth */         \
    X(SeeQuiet,       26,    5,    60,   4)  /* SEE pruning, quiets: -this * lmrDepth^2 */    \
    X(SeeNoisy,       89,   30,   200,   9)  /* SEE pruning, captures: -this * depth */       \
    X(SingularMul,    20,    5,    50,   3)  /* singular beta: ttScore - this * depth / 10 */ \
    X(DoubleExt,      26,    5,    80,   4)  /* double extension margin */                    \
    X(LmrBase,        81,    0,   200,   8)  /* reduction: base/100 + ln d ln m / (div/100) */ \
    X(LmrDiv,        221,  150,   400,  12)                                                    \
    X(LmrHistDiv,   7880, 3000, 16000, 500)  /* one ply less reduction per this much history */ \
    X(BonusMul,      182,   60,   300,  12)  /* history bonus: min(mul * depth - sub, max) */ \
    X(BonusSub,      107,    0,   300,  15)                                                    \
    X(BonusMax,     1598,  800,  3000, 100)                                                    \
    X(BonusMargin,    81,   20,   200,  10)  /* cutoffs this far above beta count a ply more */ \
    X(AspWindow,      18,    8,    60,   3)  /* first aspiration window half-width */            \
    X(TbBonus,        15,    0,    60,   4)  /* our side's bonus with TbPieces pieces or fewer */ \
    X(TbPieces,        7,    3,     7,   1)                                                    \
    X(Mcts,            0,    0,     1,   1)  /* 1: MCTS at the root, alpha-beta at the leaves */  \
    X(MctsLeafDepth,   5,    1,    12,   1)  /* MCTS: depth of each leaf's alpha-beta search */   \
    X(MctsCpuct,     150,   25,   600,  25)  /* MCTS: exploration weight, x100 */                \
    X(MctsPriorT,    100,   20,   400,  20)  /* MCTS: move-guess softmax temperature, cp */

namespace tune {
#define RUBY_DEFINE(name, value, lo, hi, step) static int name = value;
RUBY_TUNABLES(RUBY_DEFINE)
#undef RUBY_DEFINE
}

static int lmrTable[64][64];

static void initLmr() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++)
            lmrTable[d][m] = int(tune::LmrBase / 100.0 + std::log(d) * std::log(m) / (tune::LmrDiv / 100.0));
}

namespace {
struct LmrSetup {
    LmrSetup() { initLmr(); }
} lmrSetup;
}

static const Tunable tunableList[] = {
#define RUBY_ENTRY(name, value, lo, hi, step) {#name, &tune::name, value, lo, hi, step},
    RUBY_TUNABLES(RUBY_ENTRY)
#undef RUBY_ENTRY
};

const Tunable* tunables(int& count) {
    count = int(sizeof(tunableList) / sizeof(tunableList[0]));
    return tunableList;
}

bool setTunable(const std::string& name, int value) {
    for (const Tunable& t : tunableList)
        if (name == t.name) {
            *t.value = std::clamp(value, t.min, t.max);
            if (t.value == &tune::LmrBase || t.value == &tune::LmrDiv) initLmr();
            return true;
        }
    return false;
}

static int statBonus(int depth) { return std::min(tune::BonusMul * depth - tune::BonusSub, tune::BonusMax); }

// Move statistics drift towards the bonus and saturate around +-16384.
static void gravity(int16_t& entry, int bonus) {
    int v = entry;
    v += bonus - v * std::abs(bonus) / 16384;
    entry = int16_t(std::clamp(v, -16000, 16000));
}

// ---------------------------------------------------------------- worker threads
struct Stack {
    int staticEval = EVAL_NONE;
    Move move = NO_MOVE, excluded = NO_MOVE;
    int piece = 0, to = 0;                                // the move played from this ply
    Move killers[2] = {NO_MOVE, NO_MOVE};
    int doubleExtensions = 0;
    bool ttPv = false;
    uint64_t threatKey = 0;                               // position whose threats are stored below
    Bitboard threats = 0;                                 // squares the opponent attacks there
};

const int SCORE_TT = 1 << 30, SCORE_GOOD_NOISY = 1 << 28, SCORE_KILLER = 1 << 27, SCORE_BAD_NOISY = -(1 << 28);

struct Worker {
    int id = 0;
    Board board;
    std::atomic<uint64_t> nodes{0};
    uint64_t tbHits = 0;
    int selDepth = 0, rootDepth = 0;
    Result result;

    Stack stackBase[MAX_PLY + 10];
    int16_t history[2][2][2][64][64];                     // [side][from attacked][to attacked][from][to]
    int16_t captureHistory[13][64][7];
    Move counterMoves[13][64];
    int16_t contHist[13][64][13][64];                     // [previous piece][its square][piece][square]
    // Correction history: how far searches have found the static eval to be off, for positions with
    // the same pawns and side to move. Stored in 1/256ths of a centipawn.
    static constexpr int CORR_SIZE = 16384, CORR_GRAIN = 256, CORR_MAX = 32 * CORR_GRAIN;   // at most 32cp either way
    int16_t pawnCorr[2][CORR_SIZE];
    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pvLength[MAX_PLY + 1];
    uint64_t rootNodes[64][64];                           // nodes spent below each root move

    Worker() { clearStats(); }

    void clearStats() {
        std::memset(history, 0, sizeof(history));
        std::memset(captureHistory, 0, sizeof(captureHistory));
        std::memset(counterMoves, 0, sizeof(counterMoves));
        std::memset(contHist, 0, sizeof(contHist));
        std::memset(pawnCorr, 0, sizeof(pawnCorr));
    }

    int16_t& pawnCorrEntry() {
        // Mix both sides' pawns so every pawn square affects the index (splitmix64's finaliser).
        uint64_t k = board.pieces[WP] ^ board.pieces[BP] * 0x9E3779B97F4A7C15ull;
        k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
        k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
        return pawnCorr[board.side][(k ^ (k >> 31)) & (CORR_SIZE - 1)];
    }
    // The static eval: the network's, plus what the pawn correction history has learned. Positions
    // with TbPieces pieces or fewer get TbBonus for our side: the tablebases play them perfectly from
    // here, while an opponent without them can still go wrong (like contempt, it favours one side).
    int correct(int raw) {
        int v = raw + pawnCorrEntry() / CORR_GRAIN;
        if (tune::TbBonus && board.pieceCount() <= tune::TbPieces)
            v += board.side == rootSide ? tune::TbBonus : -tune::TbBonus;
        return std::clamp(v, -TB_BOUND + 1, TB_BOUND - 1);
    }
    void updateCorrection(int depth, int diff) {
        int16_t& e = pawnCorrEntry();
        int weight = std::min(depth + 1, 16) / 2 + 1;   // learn slowly: one search says little
        e = int16_t(std::clamp((e * (256 - weight) + diff * CORR_GRAIN * weight) / 256, -CORR_MAX, CORR_MAX));
    }

    Stack* ss(int ply) { return &stackBase[ply + 4]; }
    bool stopped() const { return stopAll.load(std::memory_order_relaxed); }

    void countNode() {
        uint64_t n = nodes.load(std::memory_order_relaxed) + 1;
        nodes.store(n, std::memory_order_relaxed);
        if (id == 0 && (n & 1023) == 0) {
            if (stopRequested.load()) stopAll = true;
            else if (!pondering.load() && limit.hardMs >= 0 && elapsedMs() >= limit.hardMs) stopAll = true;
        }
        if (id == 0 && limit.nodes && n >= limit.nodes) stopAll = true;
    }

    int16_t* cont(int ply) { return &contHist[ss(ply)->piece][ss(ply)->to][0][0]; }

    // Squares the side not to move attacks, worked out once per position and kept on the stack.
    Bitboard threats(int ply) {
        Stack* s = ss(ply);
        if (s->threatKey == board.hash) return s->threats;
        int them = board.side ^ 1, p0 = them == WHITE ? WP : BP;
        Bitboard occ = board.occupied(), t = 0, b;
        for (b = board.pieces[p0]; b;) t |= attacks::pawn[them][popLsb(b)];
        for (b = board.pieces[p0 + 1]; b;) t |= attacks::knight[popLsb(b)];
        for (b = board.pieces[p0 + 2] | board.pieces[p0 + 4]; b;) t |= attacks::bishop(popLsb(b), occ);
        for (b = board.pieces[p0 + 3] | board.pieces[p0 + 4]; b;) t |= attacks::rook(popLsb(b), occ);
        t |= attacks::king[lsb(board.pieces[p0 + 5])];
        s->threatKey = board.hash;
        return s->threats = t;
    }
    int16_t& mainHist(Move m, int ply) {
        Bitboard t = threats(ply);
        return history[board.side][(t >> fromSq(m)) & 1][(t >> toSq(m)) & 1][fromSq(m)][toSq(m)];
    }

    int quietScore(Move m, int piece, int ply) {
        int to = toSq(m);
        return mainHist(m, ply) + cont(ply - 1)[piece * 64 + to] + cont(ply - 2)[piece * 64 + to]
               + cont(ply - 4)[piece * 64 + to];
    }

    void updateQuiet(Move m, int piece, int ply, int bonus) {
        int to = toSq(m);
        gravity(mainHist(m, ply), bonus);
        gravity(cont(ply - 1)[piece * 64 + to], bonus);
        gravity(cont(ply - 2)[piece * 64 + to], bonus);
        gravity(cont(ply - 4)[piece * 64 + to], bonus);
    }

    int capturedType(Move m) const {
        if (toSq(m) == board.ep && typeOf(board.squares[fromSq(m)]) == PAWN) return PAWN;
        return typeOf(board.squares[toSq(m)]);
    }

    // Good moves first: alpha-beta cuts far more of the tree when the best move is tried early.
    void scoreMoves(const MoveList& list, int* scores, Move ttMove, int ply) {
        Stack* s = ss(ply);
        Move counter = counterMoves[ss(ply - 1)->piece][ss(ply - 1)->to];
        for (int i = 0; i < list.size; i++) {
            Move m = list.moves[i];
            int piece = board.squares[fromSq(m)];
            if (m == ttMove) {
                scores[i] = SCORE_TT;
            } else if (board.isCapture(m) || promoOf(m)) {
                if (promoOf(m) && promoOf(m) != QUEEN) { scores[i] = SCORE_BAD_NOISY - 100000; continue; }
                int victim = capturedType(m);
                int value = 10 * SEE_VALUE[victim] + captureHistory[piece][toSq(m)][victim] / 32 + (promoOf(m) ? 8000 : 0);
                scores[i] = (board.see(m, 0) ? SCORE_GOOD_NOISY : SCORE_BAD_NOISY) + value;
            } else if (m == s->killers[0]) {
                scores[i] = SCORE_KILLER;
            } else if (m == s->killers[1]) {
                scores[i] = SCORE_KILLER - 1;
            } else if (m == counter) {
                scores[i] = SCORE_KILLER - 2;
            } else {
                scores[i] = quietScore(m, piece, ply);
            }
        }
    }

    static Move pickNext(MoveList& list, int* scores, int start) {
        int best = start;
        for (int i = start + 1; i < list.size; i++)
            if (scores[i] > scores[best]) best = i;
        std::swap(list.moves[start], list.moves[best]);
        std::swap(scores[start], scores[best]);
        return list.moves[start];
    }

    void updatePv(int ply, Move m) {
        pv[ply][0] = m;
        std::memcpy(&pv[ply][1], pv[ply + 1], sizeof(Move) * size_t(pvLength[ply + 1]));
        pvLength[ply] = pvLength[ply + 1] + 1;
    }

    void setMove(int ply, Move m, int piece) {
        Stack* s = ss(ply);
        s->move = m;
        s->piece = piece;
        s->to = toSq(m);
    }

    int qsearch(int alpha, int beta, int ply);
    int negamax(int depth, int alpha, int beta, int ply, bool cutNode);
    void iterate(bool verbose);

    // Experimental MCTS (UCI option Mcts); see the MCTS section below.
    struct MctsNode {
        Move move = NO_MOVE;
        float prior = 0;
        int visits = 0;
        double value = 0;          // sum of results, each from the view of the side that played `move`
        int first = -1, count = 0; // children: tree[first .. first + count)
        bool terminal = false;
        double termValue = 0;      // game result for the side to move, when terminal
    };
    void mctsExpand(std::vector<MctsNode>& tree, int index, int ply);
    void mcts(bool verbose);
};

static std::vector<std::unique_ptr<Worker>> workers;

static uint64_t totalNodes() {
    uint64_t n = 0;
    for (auto& w : workers) n += w->nodes.load(std::memory_order_relaxed);
    return n;
}

static uint64_t totalTbHits() {
    uint64_t n = 0;
    for (auto& w : workers) n += w->tbHits;
    return n;
}

void setThreads(int count) {
    count = std::clamp(count, 1, 256);
    while (int(workers.size()) > count) workers.pop_back();
    while (int(workers.size()) < count) {
        workers.emplace_back(new Worker());
        workers.back()->id = int(workers.size()) - 1;
    }
}

int threads() { return std::max(int(workers.size()), 1); }

void clearHash() {
    if (!table) setHashMb(16);
    for (size_t i = 0; i < tableSize; i++)
        for (TTSlot& s : table[i].slot) { s.check = 0; s.data = 0; }
    for (auto& w : workers) w->clearStats();
}

namespace {
struct DefaultSetup {
    DefaultSetup() { setHashMb(16); }                    // threads are made on first use, after board tables exist
} defaultSetup;
}

// ---------------------------------------------------------------- quiescence search
// The network only saw calm positions, so keep playing captures until the position settles.
int Worker::qsearch(int alpha, int beta, int ply) {
    pvLength[ply] = 0;
    countNode();
    if (stopped()) return 0;
    if (board.halfmove >= 100 || board.insufficientMaterial() || board.isRepetition()) return 0;
    bool inCheck = board.inCheck();
    if (ply >= MAX_PLY - 1) return inCheck ? 0 : nnue::evaluate(board);
    bool pvNode = beta - alpha > 1;

    TTData tt;
    bool hit = ttProbe(board.hash, tt);
    int ttScore = hit ? scoreFromTable(tt.score, ply) : 0;
    if (!pvNode && hit && (tt.bound & (ttScore >= beta ? BOUND_LOWER : BOUND_UPPER))) return ttScore;

    int best = -MATE, standPat = -MATE, rawEval = EVAL_NONE;
    if (!inCheck) {
        rawEval = hit && tt.eval != EVAL_NONE ? tt.eval : nnue::evaluate(board);
        standPat = correct(rawEval);
        if (hit && (tt.bound & (ttScore > standPat ? BOUND_LOWER : BOUND_UPPER))) standPat = ttScore;
        if (standPat >= beta) {
            if (!hit) ttStore(board.hash, NO_MOVE, scoreToTable(standPat, ply), rawEval, 0, BOUND_LOWER, pvNode);
            return standPat;
        }
        alpha = std::max(alpha, standPat);
        best = standPat;
    }

    MoveList list;
    board.generate(list, !inCheck);                       // in check, every escape must be tried
    int scores[256];
    scoreMoves(list, scores, hit ? tt.move : NO_MOVE, ply);
    int legal = 0;
    Move bestMove = NO_MOVE;
    for (int i = 0; i < list.size; i++) {
        Move m = pickNext(list, scores, i);
        if (!inCheck) {
            if (promoOf(m) && promoOf(m) != QUEEN) continue;
            if (!promoOf(m)) {
                int futility = standPat + SEE_VALUE[capturedType(m)] + tune::QsFutility;
                if (futility <= alpha) { best = std::max(best, futility); continue; }   // can't get back to alpha
            }
            if (!board.see(m, 0)) continue;                // loses material
        }
        int piece = board.squares[fromSq(m)];
        board.make(m);
        if (board.sideJustMovedInCheck()) { board.unmake(); continue; }
        legal++;
        setMove(ply, m, piece);
        int score = -qsearch(-beta, -alpha, ply + 1);
        board.unmake();
        if (stopped()) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (pvNode) updatePv(ply, m);
                if (score >= beta) break;
                alpha = score;
            }
        }
    }
    if (inCheck && legal == 0) return -MATE + ply;
    ttStore(board.hash, bestMove, scoreToTable(best, ply), rawEval, 0, best >= beta ? BOUND_LOWER : BOUND_UPPER,
            pvNode || (hit && tt.pv));
    return best;
}

// ---------------------------------------------------------------- main search
int Worker::negamax(int depth, int alpha, int beta, int ply, bool cutNode) {
    pvLength[ply] = 0;
    const bool root = ply == 0, pvNode = beta - alpha > 1;
    Stack* s = ss(ply);
    bool inCheck = board.inCheck();
    if (inCheck && ply < 2 * rootDepth) depth++;           // the network never saw these positions
    if (depth <= 0) return qsearch(alpha, beta, ply);

    countNode();
    if (stopped()) return 0;
    if (pvNode) selDepth = std::max(selDepth, ply + 1);

    if (!root) {
        if (board.isRepetition() || board.halfmove >= 100 || board.insufficientMaterial()) return 0;
        if (ply >= MAX_PLY - 1) return inCheck ? 0 : nnue::evaluate(board);
        alpha = std::max(alpha, -MATE + ply);              // a shorter mate is already known
        beta = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    const Move excluded = s->excluded;
    TTData tt{};
    bool ttHit = !excluded && ttProbe(board.hash, tt);
    int ttScore = ttHit ? scoreFromTable(tt.score, ply) : 0;
    Move ttMove = ttHit ? tt.move : NO_MOVE;
    if (root && pvLength[0] == 0 && result.best && !ttMove) ttMove = result.best;
    bool ttCapture = ttMove && board.isCapture(ttMove);
    // Positions that have been on a principal variation are likely to matter again.
    const bool ttPv = excluded ? s->ttPv : pvNode || (ttHit && tt.pv);
    s->ttPv = ttPv;

    if (!pvNode && ttHit && tt.depth >= depth && (tt.bound & (ttScore >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (ttMove && ttScore >= beta && !ttCapture && !promoOf(ttMove))
            updateQuiet(ttMove, board.squares[fromSq(ttMove)], ply, statBonus(depth));
        if (board.halfmove < 90) return ttScore;
    }

    // Endgame tablebases: right after a capture or pawn move, the exact result is known.
    if (!root && !excluded && board.halfmove == 0 && !board.castling && board.pieceCount() <= syzygy::largest()) {
        int wdl = syzygy::probeWdl(board);
        if (wdl >= 0) {
            tbHits++;
            int value = wdl == 4 ? TB_WIN - ply : wdl == 0 ? -TB_WIN + ply : wdl - 2;
            int bound = wdl == 4 ? BOUND_LOWER : wdl == 0 ? BOUND_UPPER : BOUND_EXACT;
            if (bound == BOUND_EXACT || (bound == BOUND_LOWER ? value >= beta : value <= alpha)) {
                ttStore(board.hash, NO_MOVE, scoreToTable(value, ply), EVAL_NONE, depth + 6, bound, ttPv);
                return value;
            }
        }
    }

    // The position's own evaluation, before searching any moves.
    int eval = EVAL_NONE, rawEval = EVAL_NONE;
    if (inCheck) {
        s->staticEval = EVAL_NONE;
    } else if (excluded) {
        eval = s->staticEval;                              // same position, worked out already
    } else {
        rawEval = ttHit && tt.eval != EVAL_NONE ? tt.eval : nnue::evaluate(board);
        s->staticEval = eval = correct(rawEval);
        if (ttHit && (tt.bound & (ttScore > eval ? BOUND_LOWER : BOUND_UPPER))) eval = ttScore;
        if (!ttHit) ttStore(board.hash, NO_MOVE, 0, rawEval, 0, BOUND_NONE, ttPv);
    }
    // Is our position better than two plies ago? If so, pruning can be bolder.
    bool improving = false;
    if (!inCheck) {
        if (ss(ply - 2)->staticEval != EVAL_NONE) improving = s->staticEval > ss(ply - 2)->staticEval;
        else if (ss(ply - 4)->staticEval != EVAL_NONE) improving = s->staticEval > ss(ply - 4)->staticEval;
        else improving = true;
    }

    if (!pvNode && !inCheck && !excluded) {
        // Razoring: hopelessly below alpha, so only captures could help.
        if (depth <= 3 && eval + tune::RazorBase + tune::RazorMul * depth <= alpha) {
            int v = qsearch(alpha, alpha + 1, ply);
            if (v <= alpha) return v;
        }
        // Reverse futility: so far above beta at low depth that the opponent can't catch up.
        if (depth <= tune::RfpDepth && eval < TB_BOUND && eval - tune::RfpMargin * (depth - improving) >= beta) return eval;
        // Null move: if passing still beats beta, a real move almost certainly would too.
        if (depth >= 3 && eval >= beta && s->staticEval >= beta && ss(ply - 1)->move != NO_MOVE
            && beta > -TB_BOUND && board.hasNonPawnMaterial(board.side)) {
            int R = tune::NmpBase + depth / tune::NmpDepthDiv + std::min((eval - beta) / tune::NmpEvalDiv, 3);
            setMove(ply, NO_MOVE, 0);
            board.makeNull();
            int v = -negamax(depth - R, -beta, -beta + 1, ply + 1, !cutNode);
            board.unmakeNull();
            if (stopped()) return 0;
            if (v >= beta) return v >= TB_BOUND ? beta : v;
        }
        // ProbCut: a capture that beats beta by a wide margin in a shallow search is very likely
        // to beat beta in a full one.
        int probBeta = beta + tune::ProbcutMargin;
        if (depth >= 5 && std::abs(beta) < TB_BOUND && !(ttHit && tt.depth >= depth - 3 && ttScore < probBeta)) {
            MoveList caps;
            board.generate(caps, true);
            int capScores[256];
            scoreMoves(caps, capScores, ttCapture ? ttMove : NO_MOVE, ply);
            for (int i = 0; i < caps.size; i++) {
                Move m = pickNext(caps, capScores, i);
                if (promoOf(m) && promoOf(m) != QUEEN) continue;
                if (!board.see(m, probBeta - s->staticEval)) continue;
                int piece = board.squares[fromSq(m)];
                board.make(m);
                if (board.sideJustMovedInCheck()) { board.unmake(); continue; }
                setMove(ply, m, piece);
                int v = -qsearch(-probBeta, -probBeta + 1, ply + 1);
                if (v >= probBeta) v = -negamax(depth - 4, -probBeta, -probBeta + 1, ply + 1, !cutNode);
                board.unmake();
                if (stopped()) return 0;
                if (v >= probBeta) {
                    ttStore(board.hash, m, scoreToTable(v, ply), rawEval, depth - 3, BOUND_LOWER, ttPv);
                    return v;
                }
            }
        }
    }

    // No stored best move to try first: this node is probably less important than it looks.
    if (!excluded && depth >= 4 && ttMove == NO_MOVE && (pvNode || cutNode)) depth--;

    MoveList list;
    board.generate(list);
    int scores[256];
    scoreMoves(list, scores, ttMove, ply);

    Move quietsTried[64], noisyTried[32];
    int quietCount = 0, noisyCount = 0;
    int best = -MATE, moveCount = 0, startAlpha = alpha;
    Move bestMove = NO_MOVE;
    bool skipQuiets = false;
    Move counter = counterMoves[ss(ply - 1)->piece][ss(ply - 1)->to];

    for (int i = 0; i < list.size; i++) {
        Move m = pickNext(list, scores, i);
        if (m == excluded) continue;
        bool capture = board.isCapture(m), quiet = !capture && !promoOf(m);
        if (skipQuiets && quiet) continue;
        int piece = board.squares[fromSq(m)];
        int hist = quiet ? quietScore(m, piece, ply) : captureHistory[piece][toSq(m)][capturedType(m)];
        bool goodNoisy = !quiet && (m == ttMove || scores[i] >= SCORE_GOOD_NOISY);

        // Pruning: skip moves that are very unlikely to matter (never before one move is searched).
        if (!root && best > -TB_BOUND && board.hasNonPawnMaterial(board.side)) {
            int lmrDepth = std::max(depth - 1 - lmrTable[std::min(depth, 63)][std::min(moveCount + 1, 63)], 0);
            if (quiet) {
                if (depth <= 8 && moveCount >= (tune::LmpBase + depth * depth) / (2 - improving)) { skipQuiets = true; continue; }
                if (!inCheck && lmrDepth <= 8 && s->staticEval + tune::FutBase + tune::FutMul * lmrDepth <= alpha) continue;
                if (lmrDepth <= 4 && hist < -tune::HistPrune * depth) continue;
                if (!board.see(m, -tune::SeeQuiet * lmrDepth * lmrDepth)) continue;
            } else if (depth <= 8 && !board.see(m, -tune::SeeNoisy * depth)) {
                continue;
            }
        }

        // Singular extension: if every other move is clearly worse than the stored best move,
        // that move deserves a deeper look.
        int extension = 0;
        if (!root && m == ttMove && !excluded && depth >= 8 && (tt.bound & BOUND_LOWER) && tt.depth >= depth - 3
            && std::abs(ttScore) < TB_BOUND && ply < 2 * rootDepth) {
            int sBeta = ttScore - tune::SingularMul * depth / 10;
            s->excluded = m;
            int v = negamax((depth - 1) / 2, sBeta - 1, sBeta, ply, cutNode);
            s->excluded = NO_MOVE;
            if (stopped()) return 0;
            if (v < sBeta) {
                extension = 1;
                if (!pvNode && v < sBeta - tune::DoubleExt && ss(ply - 1)->doubleExtensions < 8) extension = 2;
            } else if (sBeta >= beta) {
                return sBeta;                              // several moves beat beta: cut now
            } else if (ttScore >= beta) {
                extension = -2;                            // another move beats beta too: look less
            } else if (cutNode) {
                extension = -1;
            }
        }
        s->doubleExtensions = ss(ply - 1)->doubleExtensions + (extension == 2);

        board.make(m);
        if (board.sideJustMovedInCheck()) { board.unmake(); continue; }
        moveCount++;
        setMove(ply, m, piece);
        uint64_t nodesBefore = nodes.load(std::memory_order_relaxed);
        bool givesCheck = board.inCheck();
        int newDepth = depth - 1 + extension;

        int score = -MATE;
        if (depth >= 2 && moveCount > 1 + pvNode && (quiet || !goodNoisy)) {
            // Late moves are probably bad: try them shallower, and re-search if they surprise us.
            int r = lmrTable[std::min(depth, 63)][std::min(moveCount, 63)];
            r += !improving;
            r -= pvNode;
            r -= ttPv && !pvNode;                          // was on a principal variation: look closer
            r += cutNode;
            if (m == s->killers[0] || m == s->killers[1] || m == counter) r--;
            if (givesCheck) r--;
            if (ttCapture && quiet) r++;
            r -= quiet ? hist / tune::LmrHistDiv : hist / 5000;   // captures that usually work out: reduce less
            int d = std::clamp(newDepth - r, 1, std::max(newDepth, 1));
            score = -negamax(d, -alpha - 1, -alpha, ply + 1, true);
            if (score > alpha && d < newDepth) {
                // The reduced search beat alpha. Far above the best so far: look one ply deeper;
                // barely above it: one ply shallower is enough.
                newDepth += (score > best + 40 + 2 * newDepth) - (score < best + 8);
                if (d < newDepth) score = -negamax(newDepth, -alpha - 1, -alpha, ply + 1, !cutNode);
            }
        } else if (!pvNode || moveCount > 1) {
            score = -negamax(newDepth, -alpha - 1, -alpha, ply + 1, !cutNode);
        }
        if (pvNode && (moveCount == 1 || (score > alpha && (root || score < beta))))
            score = -negamax(newDepth, -beta, -alpha, ply + 1, false);
        board.unmake();
        if (stopped()) return 0;
        if (root && id == 0) rootNodes[fromSq(m)][toSq(m)] += nodes.load(std::memory_order_relaxed) - nodesBefore;

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (pvNode) updatePv(ply, m);
                if (score >= beta) break;
                alpha = score;
            }
        }
        if (quiet && quietCount < 64) quietsTried[quietCount++] = m;
        else if (!quiet && noisyCount < 32) noisyTried[noisyCount++] = m;
    }

    if (moveCount == 0) return excluded ? alpha : inCheck ? -MATE + ply : 0;   // checkmate or stalemate

    // Learn from the cutoff: reward the move that caused it, penalise the ones tried before it.
    if (best >= beta) {
        int bonus = statBonus(depth + (best > beta + tune::BonusMargin));    // a convincing cutoff teaches more
        if (!board.isCapture(bestMove) && !promoOf(bestMove)) {
            if (s->killers[0] != bestMove) {
                s->killers[1] = s->killers[0];
                s->killers[0] = bestMove;
            }
            counterMoves[ss(ply - 1)->piece][ss(ply - 1)->to] = bestMove;
            updateQuiet(bestMove, board.squares[fromSq(bestMove)], ply, bonus);
            for (int i = 0; i < quietCount; i++) updateQuiet(quietsTried[i], board.squares[fromSq(quietsTried[i])], ply, -bonus);
        } else {
            gravity(captureHistory[board.squares[fromSq(bestMove)]][toSq(bestMove)][capturedType(bestMove)], bonus);
        }
        for (int i = 0; i < noisyCount; i++) {
            Move m = noisyTried[i];
            gravity(captureHistory[board.squares[fromSq(m)]][toSq(m)][capturedType(m)], -bonus);
        }
    }

    int bound = best >= beta ? BOUND_LOWER : best > startAlpha ? BOUND_EXACT : BOUND_UPPER;
    // Teach the correction history how far off the static eval was, when the result says so: a fail
    // high only shows the eval was too low, a fail low only that it was too high.
    if (!inCheck && !excluded && rawEval != EVAL_NONE && std::abs(best) < TB_BOUND
        && (bestMove == NO_MOVE || (!board.isCapture(bestMove) && !promoOf(bestMove)))
        && !(bound == BOUND_LOWER && best <= s->staticEval) && !(bound == BOUND_UPPER && best >= s->staticEval))
        updateCorrection(depth, best - rawEval);
    if (!excluded)
        ttStore(board.hash, bestMove, scoreToTable(best, ply), rawEval, depth, bound, ttPv);
    return best;
}

// ---------------------------------------------------------------- iterative deepening
static std::string scoreText(int score) {
    if (score >= MATE_BOUND) return "mate " + std::to_string((MATE - score + 1) / 2);
    if (score <= -MATE_BOUND) return "mate -" + std::to_string((MATE + score + 1) / 2);
    return "cp " + std::to_string(score);
}

void Worker::iterate(bool verbose) {
    int lastScore = 0, stability = 0;
    Move lastBest = NO_MOVE;
    for (int depth = 1; depth <= limit.depth; depth++) {
        rootDepth = depth;
        selDepth = 0;
        int window = tune::AspWindow, alpha = -MATE, beta = MATE, score = 0;
        if (depth >= 4) {                                  // expect a score near the last one
            alpha = std::max(lastScore - window, -MATE);
            beta = std::min(lastScore + window, MATE);
        }
        for (;;) {
            score = negamax(depth, alpha, beta, 0, false);
            if (stopped()) break;
            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(score - window, -MATE);
            } else if (score >= beta) {
                beta = std::min(score + window, MATE);
            } else {
                break;
            }
            window += window / 2;
            if (window > 1000) { alpha = -MATE; beta = MATE; }
        }

        // A partly finished depth is only trusted if it found a best move at the root.
        if (pvLength[0] > 0) {
            result.best = pv[0][0];
            result.ponder = pvLength[0] > 1 ? pv[0][1] : NO_MOVE;
            if (!stopped()) {
                result.score = score;
                result.depth = depth;
            }
        }
        if (stopped()) break;
        if (id != 0) continue;

        if (verbose) {
            int64_t ms = std::max<int64_t>(elapsedMs(), 1);
            uint64_t n = totalNodes();
            std::string line = "info depth " + std::to_string(depth) + " seldepth " + std::to_string(selDepth)
                + " score " + scoreText(score) + " nodes " + std::to_string(n)
                + " nps " + std::to_string(n * 1000 / uint64_t(ms)) + " hashfull " + std::to_string(hashFull())
                + " tbhits " + std::to_string(totalTbHits()) + " time " + std::to_string(ms) + " pv";
            for (int i = 0; i < pvLength[0]; i++) line += " " + moveToUci(pv[0][i]);
            std::printf("%s\n", line.c_str());
            std::fflush(stdout);
        }

        // Time: stop sooner when the best move has been stable and took most of the effort, and
        // think longer when it keeps changing or the score is falling.
        Move bestNow = result.best;
        stability = bestNow == lastBest ? std::min(stability + 1, 10) : 0;
        if (!pondering.load() && limit.softMs >= 0) {
            static const double STABILITY[6] = {2.0, 1.4, 1.1, 0.9, 0.8, 0.75};
            uint64_t mine = std::max<uint64_t>(nodes.load(std::memory_order_relaxed), 1);
            double share = double(rootNodes[fromSq(bestNow)][toSq(bestNow)]) / double(mine);
            double effort = std::clamp(2.0 - 1.5 * share, 0.5, 1.6);
            double falling = depth > 1 ? std::clamp(1.0 + (lastScore - score) / 120.0, 0.85, 1.6) : 1.0;
            double scale = STABILITY[std::min(stability, 5)] * effort * falling;
            if (elapsedMs() >= int64_t(double(limit.softMs) * scale)) break;
        }
        if (!pondering.load() && limit.softMs >= 0 && std::abs(score) >= MATE_BOUND && depth >= (MATE - std::abs(score)) + 4) break;
        lastScore = score;
        lastBest = bestNow;
    }
}

// ---------------------------------------------------------------- MCTS (experimental)
// A tree of the first few plies, grown one position per iteration: walk down by PUCT, score the new
// position with a short alpha-beta search (MctsLeafDepth), and pass the result back up the path.
// Move guesses (priors) are a softmax over each move's quiescence score. The root move with the
// most visits is played. Single thread only.
static double winChance(int score) {
    if (score >= TB_BOUND) return 1.0;
    if (score <= -TB_BOUND) return 0.0;
    return 1.0 / (1.0 + std::pow(10.0, -score / 400.0));
}

static int scoreFromChance(double p) {
    p = std::clamp(p, 0.001, 0.999);
    return int(std::lround(-400.0 * std::log10(1.0 / p - 1.0)));
}

void Worker::mctsExpand(std::vector<MctsNode>& tree, int index, int ply) {
    MoveList legal;
    board.legalMoves(legal);
    double scores[256], weights[256], best = -1e9, total = 0;
    for (int i = 0; i < legal.size; i++) {
        Move m = legal.moves[i];
        setMove(ply, m, board.squares[fromSq(m)]);
        board.make(m);
        scores[i] = -qsearch(-MATE, MATE, ply + 1);
        board.unmake();
        best = std::max(best, scores[i]);
    }
    for (int i = 0; i < legal.size; i++) total += weights[i] = std::exp((scores[i] - best) / tune::MctsPriorT);
    int first = int(tree.size());
    for (int i = 0; i < legal.size; i++) {
        MctsNode c;
        c.move = legal.moves[i];
        c.prior = float(weights[i] / total);
        tree.push_back(c);
    }
    tree[index].first = first;
    tree[index].count = legal.size;
}

void Worker::mcts(bool verbose) {
    std::vector<MctsNode> tree;
    tree.reserve(1 << 16);
    tree.emplace_back();
    mctsExpand(tree, 0, 0);
    if (tree[0].count == 0) return;

    // "go depth N" with no other limit: a fixed number of iterations, so it ends.
    const bool depthOnly = limit.softMs < 0 && !limit.nodes && limit.depth < MAX_PLY - 1;
    const int maxIterations = depthOnly ? 25 * limit.depth : INT_MAX;
    const double cpuct = tune::MctsCpuct / 100.0;
    int path[MAX_PLY + 1], iterations = 0, treeDepth = 0;
    int64_t lastInfo = 0;

    auto mostVisited = [&](int n) {
        int best = -1;
        for (int i = 0; i < tree[n].count; i++) {
            const MctsNode& c = tree[tree[n].first + i];
            if (c.terminal && c.termValue == 0.0) return tree[n].first + i;   // mates at once
            if (best < 0 || c.visits > tree[best].visits || (c.visits == tree[best].visits && c.prior > tree[best].prior))
                best = tree[n].first + i;
        }
        return best;
    };
    auto publish = [&](bool print) {
        int n = 0, len = 0;
        while (tree[n].count > 0 && len < MAX_PLY) {
            int c = mostVisited(n);
            if (c < 0 || (len > 0 && tree[c].visits == 0)) break;
            pv[0][len++] = tree[c].move;
            n = c;
        }
        pvLength[0] = len;
        int bestChild = mostVisited(0);
        const MctsNode& b = tree[bestChild];
        result.best = b.move;
        result.ponder = len > 1 ? pv[0][1] : NO_MOVE;
        result.score = scoreFromChance(b.visits ? b.value / b.visits : 0.5);
        result.depth = std::max(treeDepth, 1);
        if (!print) return;
        int64_t ms = std::max<int64_t>(elapsedMs(), 1);
        uint64_t nodesNow = totalNodes();
        std::string line = "info depth " + std::to_string(result.depth) + " seldepth " + std::to_string(selDepth)
            + " score " + scoreText(result.score) + " nodes " + std::to_string(nodesNow)
            + " nps " + std::to_string(nodesNow * 1000 / uint64_t(ms)) + " time " + std::to_string(ms) + " pv";
        for (int i = 0; i < pvLength[0]; i++) line += " " + moveToUci(pv[0][i]);
        std::printf("%s\ninfo string mcts iterations %d tree %zu\n", line.c_str(), iterations, tree.size());
        std::fflush(stdout);
    };

    while (!stopped() && iterations < maxIterations) {
        // Iterations that end on a finished game search no nodes, so check the limits here too.
        if (stopRequested.load() || (!pondering.load() && limit.hardMs >= 0 && elapsedMs() >= limit.hardMs)) {
            stopAll = true;
            break;
        }
        // 1. Walk down: at each position the side to move picks the child with the best PUCT score.
        int n = 0, ply = 0, len = 0;
        path[len++] = 0;
        while (tree[n].count > 0 && !tree[n].terminal && ply < 96) {
            const MctsNode& node = tree[n];
            double sq = std::sqrt(double(node.visits) + 1.0);
            double fpu = (node.visits ? 1.0 - node.value / node.visits : 0.5) - 0.1;   // unvisited children
            int best = -1;
            double bestU = -1e9;
            for (int i = 0; i < node.count; i++) {
                const MctsNode& c = tree[node.first + i];
                double q = c.visits ? c.value / c.visits : fpu;
                double u = q + cpuct * c.prior * sq / (1.0 + c.visits);
                if (u > bestU) { bestU = u; best = node.first + i; }
            }
            Move m = tree[best].move;
            setMove(ply, m, board.squares[fromSq(m)]);
            board.make(m);
            ply++;
            n = best;
            path[len++] = n;
        }

        // 2. Score the position reached, for the side to move there.
        double v = 0.5;
        bool ok = true;
        if (tree[n].terminal) {
            v = tree[n].termValue;
        } else if (board.isRepetition() || board.halfmove >= 100 || board.insufficientMaterial()) {
            tree[n].terminal = true;
            v = tree[n].termValue = 0.5;
        } else {
            MoveList legal;
            board.legalMoves(legal);
            if (legal.size == 0) {
                tree[n].terminal = true;
                v = tree[n].termValue = board.inCheck() ? 0.0 : 0.5;
            } else {
                rootDepth = ply + tune::MctsLeafDepth;
                int score = negamax(tune::MctsLeafDepth, -MATE, MATE, ply, false);
                if (stopped()) ok = false;
                else {
                    v = winChance(score);
                    if (tree[n].count == 0) mctsExpand(tree, n, ply);
                    if (stopped()) ok = false;
                }
            }
        }
        for (int i = 0; i < ply; i++) board.unmake();
        if (!ok) break;                                    // an interrupted leaf search proves nothing

        // 3. Back up: each node's value is from the view of the side that played its move.
        double r = 1.0 - v;
        for (int i = len - 1; i >= 0; i--) {
            tree[path[i]].visits++;
            tree[path[i]].value += r;
            r = 1.0 - r;
        }
        iterations++;
        treeDepth = std::max(treeDepth, ply);
        if (ply == 1 && tree[n].terminal && v == 0.0 && !pondering.load() && !depthOnly) break;   // mate in one

        if (!pondering.load() && limit.softMs >= 0 && elapsedMs() >= limit.softMs) break;
        if (verbose && id == 0 && elapsedMs() - lastInfo >= 1000) {
            publish(true);
            lastInfo = elapsedMs();
        }
    }
    publish(verbose && id == 0);
}

static void prepare(Worker& w, const Board& board) {
    w.board = board;
    w.nodes = 0;
    w.tbHits = 0;
    w.result = Result();
    for (Stack& s : w.stackBase) s = Stack();
    std::memset(w.rootNodes, 0, sizeof(w.rootNodes));
    std::memset(w.pvLength, 0, sizeof(w.pvLength));
}

Result think(Board& board, const Limits& limits, bool verbose) {
    if (workers.empty()) setThreads(1);
    limit = limits;
    rootSide = board.side;
    stopAll = false;
    generation++;
    clockStart = nowMs();

    Result result;
    MoveList legal;
    board.legalMoves(legal);
    if (legal.size == 0) return result;

    for (auto& w : workers) prepare(*w, board);
    if (tune::Mcts) {                                      // experimental, single thread
        workers[0]->mcts(verbose);
        stopAll = true;
        result = workers[0]->result;
        result.nodes = totalNodes();
        if (result.best == NO_MOVE) result.best = legal.moves[0];
        return result;
    }
    std::vector<std::thread> helpers;
    for (size_t i = 1; i < workers.size(); i++) helpers.emplace_back([i] { workers[i]->iterate(false); });
    workers[0]->iterate(verbose);
    stopAll = true;
    for (auto& t : helpers) t.join();

    result = workers[0]->result;
    result.nodes = totalNodes();
    if (result.best == NO_MOVE) result.best = legal.moves[0];   // always have something to play

    // The reply to ponder on: from the principal variation, or failing that the hash table.
    if (result.ponder == NO_MOVE) {
        board.make(result.best);
        TTData tt;
        MoveList replies;
        board.legalMoves(replies);
        if (ttProbe(board.hash, tt))
            for (int i = 0; i < replies.size; i++)
                if (replies.moves[i] == tt.move) result.ponder = tt.move;
        board.unmake();
    }
    return result;
}

Move pickWeak(Board& board, int depth, int temperature) {
    static std::mt19937 rng(std::random_device{}());
    if (workers.empty()) setThreads(1);
    limit = Limits();
    stopAll = false;
    stopRequested = false;
    clockStart = nowMs();
    Worker& w = *workers[0];
    prepare(w, board);
    w.rootDepth = depth;

    MoveList legal;
    w.board.legalMoves(legal);
    if (legal.size == 0) return NO_MOVE;
    int scores[256], best = -MATE;
    for (int i = 0; i < legal.size; i++) {
        Move m = legal.moves[i];
        w.setMove(0, m, w.board.squares[fromSq(m)]);
        w.board.make(m);
        scores[i] = std::clamp(-w.negamax(depth - 1, -MATE, MATE, 1, false), -3000, 3000);
        w.board.unmake();
        best = std::max(best, scores[i]);
    }
    // Each move's chance is exp(-(how much worse than the best) / temperature).
    double weights[256], total = 0;
    for (int i = 0; i < legal.size; i++) total += weights[i] = std::exp(double(scores[i] - best) / temperature);
    double r = std::uniform_real_distribution<double>(0, total)(rng);
    for (int i = 0; i < legal.size; i++) {
        r -= weights[i];
        if (r <= 0) return legal.moves[i];
    }
    return legal.moves[legal.size - 1];
}

}  // namespace search
