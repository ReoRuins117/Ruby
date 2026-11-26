// nnue.h - loads ruby_small.bin and evaluates positions with integer maths.
// The file format and formulas are documented at the top of train.py.
#pragma once
#include "board.h"
#include <string>

namespace nnue {
bool load(const std::string& path);    // returns false if the file is missing or the wrong size
bool loaded();
int evaluate(const Board& board);      // centipawns from the side to move's view

// Optional policy head (ruby_policy.bin, from train_policy.py): scores quiet moves for ordering,
// reading the same accumulator as the eval. It belongs to one network, recognised by a fingerprint
// of that network's file, and is only used while that network is the loaded one.
bool loadPolicy(const std::string& path);   // false if missing, malformed or made for another network
bool policyLoaded();                         // a head was read (it may not match the current network)
bool policyReady();                          // a head is loaded and matches the current network
// Logits of the quiet moves in list (65280 = 1.0; higher = more likely best). Others get 0.
void policyScores(const Board& board, const MoveList& list, int32_t* out);
}
