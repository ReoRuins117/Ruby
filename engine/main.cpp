// main.cpp - Ruby's UCI interface, plus commands for testing the engine.
//
// Test commands (type these after starting ruby.exe):
//   perfttest            check move generation against known correct counts
//   divide <depth>       perft of the current position, split by first move
//   evaltest <file>      compare evals with the values Python calculated
//   updatetest           check move-by-move eval updates against evals calculated from scratch
//   evalspeed            time move-by-move evals along a fixed random walk (compares networks)
//   booktest             show what the opening book plays from the start position
//   tbtest               ask the Lichess tablebase about a sample endgame
//   bench                search some positions and report speed
//   tunables             list the tunable search numbers (name, int, value, min, max, step, rate) for SPSA
//   eval, d              show the current position's eval or FEN
#include "board.h"
#include "book.h"
#include "nnue.h"
#include "search.h"
#include "syzygy.h"
#include "tablebase.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <random>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

static Board board;
static std::thread worker;
static bool useBook = true, useTablebase = true;
static int64_t moveOverhead = 50;                   // spare milliseconds per move for GUI and network delays
static int64_t moveLag = 0;                         // real clock each move costs beyond thinking (network,
                                                    // GUI); a reserve is kept for every move still to come
static int timeMoves = 35;                          // plan for this many more moves when the GUI doesn't say
static int timeOppPct = 50;                         // how much the clock lead over the opponent stretches the budget
static int64_t tbMinTime = 1000;                    // only ask the online tablebase with more time than this (ms)
static std::string syzygyPath = "<empty>";

// Strength levels, weakest first. The last plays at full strength; the others score every move with
// a shallow search and pick one at random, favouring better moves (see search::pickWeak).
struct Level { const char* name; int depth, temperature, bookPlies; };
static const Level LEVELS[] = {
    {"blunderbuss",     2,  90,   6},          // about 1000 on Stockfish's scale
    {"furious_chicken", 3,  55,   8},          // aiming for about 1300
    {"squidinator",     5,  25,  12},          // aiming for about 1800
    {"uncle_sam",       0,   0, 999},
};
static const int NUM_LEVELS = 4;
static int level = NUM_LEVELS - 1;
static std::string evalFile, bookFile;

static std::string exeFolder() {
#ifdef _WIN32
    char path[MAX_PATH];
    GetModuleFileNameA(nullptr, path, MAX_PATH);
    std::string s(path);
    return s.substr(0, s.find_last_of("\\/") + 1);
#else
    return "./";
#endif
}

static void waitForSearch() {
    if (worker.joinable()) worker.join();
}

static void loadNetwork() {
    if (nnue::load(evalFile)) std::cout << "info string loaded network " << evalFile << std::endl;
    else std::cout << "info string ERROR could not load network " << evalFile << std::endl;
}

// ---------------------------------------------------------------- UCI commands
static void setPosition(std::istringstream& in) {
    std::string word;
    in >> word;
    if (word == "startpos") {
        board.setFen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        in >> word;                                 // "moves", if present
    } else if (word == "fen") {
        std::string fen;
        while (in >> word && word != "moves") fen += word + " ";
        if (!board.setFen(fen)) std::cout << "info string ERROR bad FEN" << std::endl;
    }
    while (in >> word) {
        Move m;
        if (!board.parseUci(word, m)) {
            std::cout << "info string ERROR illegal move " << word << std::endl;
            break;
        }
        board.make(m);
    }
}

static void go(std::istringstream& in) {
    search::Limits limits;
    int64_t time[2] = {-1, -1}, increment[2] = {0, 0}, moveTime = -1;
    int movesToGo = 0;
    bool infinite = false, ponder = false;
    std::string word;
    while (in >> word) {
        if (word == "ponder") ponder = true;
        if (word == "wtime") in >> time[WHITE];
        else if (word == "btime") in >> time[BLACK];
        else if (word == "winc") in >> increment[WHITE];
        else if (word == "binc") in >> increment[BLACK];
        else if (word == "movestogo") in >> movesToGo;
        else if (word == "movetime") in >> moveTime;
        else if (word == "depth") in >> limits.depth;
        else if (word == "nodes") in >> limits.nodes;
        else if (word == "infinite") infinite = true;
    }
    limits.depth = std::clamp(limits.depth, 1, search::MAX_PLY - 1);

    // Time: plan for about TimeMoves more moves. The pool is the clock plus the increments still to
    // come, minus MoveLag for each of those moves. Without an increment that lag is a fixed cost per
    // move that thinking faster can't avoid (about 0.2 s a move on Lichess), so keeping it in reserve
    // stops long games from flagging. A clock lead over the opponent stretches the budget and a
    // deficit shrinks it. The search then stretches or shrinks that by how settled it is, but never
    // past the hard limit.
    int64_t remaining = time[board.side], inc = increment[board.side];
    int64_t theirs = time[!board.side], theirInc = increment[!board.side];
    if (moveTime >= 0) {
        limits.hardMs = std::max<int64_t>(moveTime - moveOverhead, 1);   // a fixed time: use all of it
    } else if (remaining >= 0) {
        int64_t usable = std::max<int64_t>(remaining - moveOverhead, 1);
        int mtg = movesToGo > 0 ? std::min(movesToGo, 50) : timeMoves;
        int64_t pool = std::max<int64_t>(usable + inc * (mtg - 1) - moveLag * (mtg + 2), 1);
        double factor = 1.0;
        if (theirs > 0 && movesToGo == 0) {
            double ratio = double(remaining + inc * mtg) / double(theirs + theirInc * mtg);
            factor = std::clamp(1.0 + timeOppPct / 100.0 * (ratio - 1.0), 0.75, 1.33);
        }
        int64_t base = int64_t(double(pool) / mtg * factor);
        if (usable < 3 * inc) base = usable / 4;           // nearly flagging: the increment is all we have
        limits.softMs = std::max<int64_t>(std::min(base, usable / 3), 1);
        limits.hardMs = std::max<int64_t>(std::min(base * 4, usable / (movesToGo == 1 ? 2 : 4)), limits.softMs);
        std::cout << "info string time soft " << limits.softMs << " hard " << limits.hardMs << std::endl;
    }

    search::stopRequested = false;
    search::pondering = ponder;
    worker = std::thread([limits, infinite, remaining, moveTime] {
        Move choice = NO_MOVE;
        const Level& lv = LEVELS[level];
        bool full = level == NUM_LEVELS - 1;
        int ply = (board.fullmove - 1) * 2 + board.side;
        // Book and tablebase are skipped for "go infinite", which means the user wants analysis.
        if (!infinite) {
            // The book only knows the standard start, so it sits out Chess960 games.
            if (useBook && !chess960 && ply < lv.bookPlies && book::pick(board, choice)) {
                std::cout << "info string book move" << std::endl;
            } else if (!full) {
                choice = search::pickWeak(board, lv.depth, lv.temperature);
            } else {
                std::string category;
                Move tbMove;
                if (board.pieceCount() <= syzygy::largest() && syzygy::probeRoot(board, tbMove, category)) {
                    choice = tbMove;
                    std::cout << "info string syzygy says " << category << std::endl;
                } else if (int64_t avail = moveTime >= 0 ? moveTime : remaining;
                           useTablebase && avail > tbMinTime && board.pieceCount() <= 7
                           && tablebase::probe(board, tbMove, category, int(std::clamp<int64_t>(avail / 8, 250, 1000)))) {
                    choice = tbMove;
                    std::cout << "info string online tablebase says " << category << std::endl;
                }
                if (choice == NO_MOVE && useTablebase && board.pieceCount() <= 9 && board.pieceCount() > 7)
                    tablebase::warm();                       // 7 pieces is near: have the connection ready
            }
        }
        Move ponderMove = NO_MOVE;
        if (choice == NO_MOVE) {
            search::Result r = search::think(board, limits, true);
            choice = r.best;
            ponderMove = r.ponder;
        }
        // UCI: while pondering or analysing, the answer waits for "ponderhit" or "stop".
        while ((infinite || search::pondering) && !search::stopRequested)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::string line = "bestmove " + (choice == NO_MOVE ? std::string("0000") : moveToUci(choice));
        if (ponderMove != NO_MOVE) line += " ponder " + moveToUci(ponderMove);
        std::cout << line << std::endl;
    });
}

static void setOption(std::istringstream& in) {
    std::string word, name, value;
    in >> word;                                     // "name"
    while (in >> word && word != "value") name += (name.empty() ? "" : " ") + word;
    while (in >> word) value += (value.empty() ? "" : " ") + word;
    if (name == "Hash") search::setHashMb(std::atoi(value.c_str()));
    else if (name == "Threads") search::setThreads(std::atoi(value.c_str()));
    else if (name == "MoveOverhead") moveOverhead = std::max(0, std::atoi(value.c_str()));
    else if (name == "MoveLag") moveLag = std::clamp(std::atoi(value.c_str()), 0, 2000);
    else if (name == "TimeMoves") timeMoves = std::clamp(std::atoi(value.c_str()), 10, 80);
    else if (name == "TimeOppPct") timeOppPct = std::clamp(std::atoi(value.c_str()), 0, 200);
    else if (name == "TablebaseMinTime") tbMinTime = std::clamp(std::atoi(value.c_str()), 0, 600000);
    else if (name == "Ponder") {}                   // nothing to set: "go ponder" says when to ponder
    else if (name == "SyzygyPath") {
        syzygyPath = value;
        if (syzygy::init(value)) std::cout << "info string syzygy tables up to " << syzygy::largest() << " pieces" << std::endl;
        else if (value != "<empty>" && !value.empty()) std::cout << "info string ERROR no syzygy tables in " << value << std::endl;
    }
    else if (name == "UCI_Chess960") chess960 = value == "true";
    else if (name == "OwnBook") useBook = value == "true";
    else if (name == "Tablebase") useTablebase = value == "true";
    else if (name == "EvalFile") { evalFile = value; loadNetwork(); }
    else if (name == "BookFile") { bookFile = value; book::load(bookFile); }
    else if (name == "Level") {
        for (int i = 0; i < NUM_LEVELS; i++)
            if (value == LEVELS[i].name) level = i;
    }
    else search::setTunable(name, std::atoi(value.c_str()));
}

// The search's tunable numbers, as UCI options or as a tuner's list (name, int, value, min, max,
// step, learning rate), the format OpenBench and fishtest use for SPSA.
static void printTunables(bool asOptions) {
    int count = 0;
    const search::Tunable* t = search::tunables(count);
    for (int i = 0; i < count; i++) {
        if (asOptions)
            std::cout << "option name " << t[i].name << " type spin default " << t[i].defaultValue
                      << " min " << t[i].min << " max " << t[i].max << "\n";
        else
            std::cout << t[i].name << ", int, " << *t[i].value << ", " << t[i].min << ", " << t[i].max
                      << ", " << t[i].step << ", 0.002\n";
    }
    std::cout << std::flush;
}

// ---------------------------------------------------------------- test commands
// Perft of the current position split by first move, in the same form as Stockfish's "go perft",
// so the two outputs can be compared line by line to find a move generation bug.
static void divide(int depth) {
    MoveList list;
    board.legalMoves(list);
    uint64_t total = 0;
    for (int i = 0; i < list.size; i++) {
        board.make(list.moves[i]);
        uint64_t n = board.perft(depth - 1);
        board.unmake();
        total += n;
        std::cout << moveToUci(list.moves[i]) << ": " << n << "\n";
    }
    std::cout << "\nNodes searched: " << total << std::endl;
}

static void perftTest() {
    struct Case { const char* fen; int depth; uint64_t nodes; };
    static const Case cases[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594},
        // Chess960 (counts from Stockfish). The last names its castling rooks by file, because
        // each is the inner of two rooks on its side of the king.
        {"bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w KQkq - 2 9", 5, 8146062},
        {"1r1kbbnr/pp1ppppp/2p5/8/8/8/PPPPPPPP/RKRNBBNQ w Kq - 0 1", 5, 5378249},
        {"1r2rk2/p3p2p/8/8/8/8/P3P2P/1R2RK2 w Ee - 0 1", 5, 5166692},
    };
    int failed = 0;
    for (const Case& c : cases) {
        Board test;
        test.setFen(c.fen);
        uint64_t hashBefore = test.hash;
        uint64_t got = test.perft(c.depth);
        bool ok = got == c.nodes && test.hash == hashBefore && test.fen() == c.fen;
        failed += !ok;
        std::cout << (ok ? "PASS " : "FAIL ") << "depth " << c.depth << ": got " << got
                  << ", expected " << c.nodes << "  " << c.fen << std::endl;
    }
    std::cout << (failed ? "perfttest FAILED" : "perfttest passed") << std::endl;
}

static void evalTest(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::cout << "Can't open " << path << std::endl; return; }
    std::string line;
    int total = 0, failed = 0, worst = 0;
    while (std::getline(in, line)) {
        size_t split = line.find(';');
        if (split == std::string::npos) continue;
        Board test;
        test.setFen(line.substr(split + 1));
        int expected = std::atoi(line.c_str()), got = nnue::evaluate(test);
        int gap = std::abs(expected - got);
        worst = std::max(worst, gap);
        total++;
        if (gap > 1 && ++failed <= 5)                // Python rounds; C++ truncates; 1 cp is expected
            std::cout << "FAIL got " << got << ", expected " << expected << ": " << line.substr(split + 1) << std::endl;
    }
    std::cout << "evaltest " << (failed || !total ? "FAILED" : "passed") << ": " << total
              << " positions, largest gap " << worst << " cp" << std::endl;
}

// Makes and unmakes random moves (and some null moves), evaluating only now and then so that
// updates are chained across several moves, and compares each eval with a fresh board's.
static void updateTest() {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        // Chess960: queen-side castling swaps the king and rook; king-side castling moves the king 3 squares.
        "2rk3r/pppppppp/8/8/8/8/PPPPPPPP/2RK3R w KQkq - 0 1",
        "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w KQkq - 2 9",
    };
    std::mt19937 rng(12345);
    int checks = 0, failed = 0;
    for (const char* fen : fens) {
        Board test;
        test.setFen(fen);
        int made = 0;
        std::vector<bool> wasNull;
        for (int step = 0; step < 40000; step++) {
            MoveList list;
            test.legalMoves(list);
            bool goBack = made > 0 && (list.size == 0 || made >= 30 || rng() % 3 == 0);
            if (goBack) {
                if (wasNull.back()) test.unmakeNull(); else test.unmake();
                wasNull.pop_back();
                made--;
            } else if (!test.inCheck() && rng() % 10 == 0) {
                test.makeNull();
                wasNull.push_back(true);
                made++;
            } else if (list.size) {
                test.make(list.moves[rng() % unsigned(list.size)]);
                wasNull.push_back(false);
                made++;
            }
            if (rng() % 4 == 0) {
                Board fresh;
                fresh.setFen(test.fen());
                int got = nnue::evaluate(test), expected = nnue::evaluate(fresh);
                checks++;
                if (got != expected && ++failed <= 5)
                    std::cout << "FAIL got " << got << ", expected " << expected << ": " << test.fen() << std::endl;
            }
        }
    }
    std::cout << "updatetest " << (failed ? "FAILED" : "passed") << ": " << checks << " positions checked" << std::endl;
}

// Makes and unmakes random moves, as a search does, and evaluates every position. The walk is
// the same for every network, so the time per eval compares networks fairly.
static void evalSpeed(bool withEval = true) {
    static const char* fens[] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    std::mt19937 rng(777);
    long long evals = 0, checksum = 0;
    auto start = std::chrono::steady_clock::now();
    for (const char* fen : fens) {
        Board test;
        test.setFen(fen);
        int made = 0;
        for (int step = 0; step < 300000; step++) {
            MoveList list;
            test.legalMoves(list);
            if (made > 0 && (list.size == 0 || made >= 12 || rng() % 2 == 0)) {
                test.unmake();
                made--;
            } else if (list.size) {
                test.make(list.moves[rng() % unsigned(list.size)]);
                made++;
            }
            if (withEval) checksum += nnue::evaluate(test);
            evals++;
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << evals << " evals in " << int(ms) << " ms (including move generation) = "
              << int(evals / ms * 1000) << " per second, checksum " << checksum << std::endl;
}

static void bench() {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };
    uint64_t nodes = 0;
    auto start = std::chrono::steady_clock::now();
    for (const char* fen : fens) {
        Board test;
        test.setFen(fen);
        search::Limits limits;
        limits.depth = 9;
        search::stopRequested = false;
        search::Result r = search::think(test, limits, false);
        nodes += r.nodes;
        std::cout << "depth " << r.depth << " best " << moveToUci(r.best) << " score " << r.score
                  << " nodes " << r.nodes << "  " << fen << std::endl;
    }
    int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    std::cout << nodes << " nodes in " << ms << " ms = " << nodes * 1000 / uint64_t(std::max<int64_t>(ms, 1)) << " nodes/s" << std::endl;
}

static void bookTest() {
    book::load(bookFile);
    std::cout << book::size() << " book positions" << std::endl;
    Board test;
    for (int i = 0; i < 8; i++) {
        Move m;
        if (book::pick(test, m)) std::cout << moveToUci(m) << " ";
        else std::cout << "(out of book)";
    }
    std::cout << std::endl;
}

static void tablebaseTest() {
    Board test;
    test.setFen("4k3/6KP/8/8/8/8/7p/8 w - - 0 1");
    // Warm-up first, as a game does at 8-9 pieces, then two lookups: both should cost about one round trip.
    tablebase::warm();
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    for (int i = 0; i < 2; i++) {
        Move m;
        std::string category;
        auto start = std::chrono::steady_clock::now();
        bool ok = tablebase::probe(test, m, category, 1000);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        if (ok) std::cout << moveToUci(m) << " (" << category << "), expected h7h8q (win), " << ms << " ms" << std::endl;
        else std::cout << "No tablebase answer (offline?) after " << ms << " ms" << std::endl;
    }
}

// ---------------------------------------------------------------- main loop
int main() {
    std::string folder = exeFolder();
    evalFile = folder + "ruby_small.bin";
    bookFile = folder + "..\\Opening_Book.json";
    nnue::load(evalFile);

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") {
            std::cout << "id name Ruby\nid author Joshua\n"
                      << "option name Hash type spin default 16 min 1 max 16384\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name Ponder type check default false\n"
                      << "option name MoveOverhead type spin default 50 min 0 max 5000\n"
                      << "option name MoveLag type spin default 0 min 0 max 2000\n"
                      << "option name TimeMoves type spin default 35 min 10 max 80\n"
                      << "option name TimeOppPct type spin default 50 min 0 max 200\n"
                      << "option name TablebaseMinTime type spin default 1000 min 0 max 600000\n"
                      << "option name SyzygyPath type string default <empty>\n"
                      << "option name UCI_Chess960 type check default false\n"
                      << "option name UCI_Chess960 type check default false\n"
                      << "option name OwnBook type check default true\n"
                      << "option name Tablebase type check default true\n"
                      << "option name EvalFile type string default " << evalFile << "\n"
                      << "option name BookFile type string default " << bookFile << "\n"
                      << "option name Level type combo default uncle_sam"
                      << " var blunderbuss var furious_chicken var squidinator var uncle_sam\n";
            printTunables(true);
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            waitForSearch();
            if (!nnue::loaded()) loadNetwork();
            if (useBook && !book::size()) book::load(bookFile);
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            waitForSearch();
            search::clearHash();
        } else if (cmd == "position") {
            waitForSearch();
            setPosition(in);
        } else if (cmd == "go") {
            waitForSearch();
            if (!nnue::loaded()) { std::cout << "info string ERROR no network loaded" << std::endl; continue; }
            if (useBook && !book::size()) book::load(bookFile);
            go(in);
        } else if (cmd == "ponderhit") {
            search::ponderHit();
        } else if (cmd == "stop") {
            search::stopRequested = true;
            search::pondering = false;
            waitForSearch();
        } else if (cmd == "setoption") {
            waitForSearch();
            setOption(in);
        } else if (cmd == "quit") {
            search::stopRequested = true;
            search::pondering = false;
            break;
        } else if (cmd == "tunables") { printTunables(false);
        } else if (cmd == "perfttest") { perftTest();
        } else if (cmd == "divide") {
            int depth = 1;
            in >> depth;
            divide(std::max(depth, 1));
        } else if (cmd == "evaltest") {
            std::string path = folder + "tests\\eval_vectors.txt";
            in >> path;
            evalTest(path);
        } else if (cmd == "updatetest") { updateTest();
        } else if (cmd == "bench") { bench();
        } else if (cmd == "evalspeed") { std::string arg; in >> arg; evalSpeed(arg != "noeval");
        } else if (cmd == "booktest") { bookTest();
        } else if (cmd == "tbtest") { tablebaseTest();
        } else if (cmd == "eval") { std::cout << nnue::evaluate(board) << " cp" << std::endl;
        } else if (cmd == "d") { std::cout << board.fen() << std::endl;
        }
    }
    // Input closed (the GUI quit or was killed): end any ponder or infinite search, which would
    // otherwise wait forever for a "stop" that can no longer arrive.
    search::stopRequested = true;
    search::pondering = false;
    waitForSearch();
    return 0;
}
