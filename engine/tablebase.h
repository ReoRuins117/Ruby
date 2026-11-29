// tablebase.h - asks the Lichess online tablebase for the best endgame move.
#pragma once
#include "board.h"
#include <string>

namespace tablebase {
// Looks up the position when it has 7 pieces or fewer and no castling rights.
// Returns false, so the engine searches normally, when offline or when the answer is unknown.
// Each network step (name lookup, connect, send, reply) gives up after timeoutMs. The connection
// stays open between lookups, so after the first one a lookup costs about one round trip.
bool probe(Board& board, Move& out, std::string& category, int timeoutMs = 1000);
// Opens the connection in the background (no waiting) unless it was used in the last 20 s, so the
// first real lookup, once the game is down to 7 pieces, doesn't pay for the handshake.
void warm();
}
