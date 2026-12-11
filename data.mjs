export function random(seed) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

// A synthetic corpus with four grammars, each using its own eight-token alphabet.
export function dataset(size, seed, validation = false) {
  const rng = random(seed);
  return Array.from({ length: size }, () => {
    let index;
    do {
      index = Math.floor(rng() * 2048);
    } while ((Math.imul(index ^ (index >>> 4), 2654435761) >>> 0) % 5 === 0 !== validation);
    const grammar = index >>> 9;
    const a = (index >>> 6) & 7;
    const b = (index >>> 3) & 7;
    const c = index & 7;
    const rules = [a + b, b + c, a + 2 * c, a ^ b ^ c];
    const offset = grammar * 8;
    const target = rng() < 0.1 ? Math.floor(rng() * 8) : rules[grammar] % 8;
    return { tokens: [a, b, c].map(token => token + offset), target: target + offset };
  });
}

