import { writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { performance } from 'node:perf_hooks';
import { dataset, random } from './data.mjs';
import { Model } from './model.mjs';

const settings = { steps: 700, batchSize: 32, learningRate: 0.003, balance: 0.1,
  trainSize: 8192, validationSize: 1024, seeds: [11, 23, 37] };
const train = dataset(settings.trainSize, 1701);
const valid = dataset(settings.validationSize, 2909, true);
const trainKeys = new Set(train.map(item => item.tokens.join(',')));
if (valid.some(item => trainKeys.has(item.tokens.join(',')))) throw new Error('Data split overlaps');
function trainRun(experts, seed, steps) {
  const model = new Model(experts, seed);
  const rng = random(seed + 500);
  const curve = [];
  let trainingMs = 0;
  for (let step = 1; step <= steps; step++) {
    const batch = Array.from({ length: settings.batchSize }, () => train[Math.floor(rng() * train.length)]);
    const start = performance.now();
    model.train(batch, settings.learningRate, settings.balance);
    trainingMs += performance.now() - start;
    if (step % 100 === 0 || step === steps) curve.push({ step, ...model.evaluate(valid) });
  }
  return { experts, seed, total: model.total, active: model.active, trainingMs, curve };
}
for (const experts of [2, 4, 8]) trainRun(experts, 97, 40);
const runs = [];
for (const [i, seed] of settings.seeds.entries()) {
  const options = [2, 4, 8];
  for (const experts of [...options.slice(i), ...options.slice(0, i)]) {
    const run = trainRun(experts, seed, settings.steps);
    runs.push(run);
    console.log(experts, seed, run.curve.at(-1), Math.round(run.trainingMs));
  }
}
writeFileSync('results.json', JSON.stringify({
  settings, platform: { node: process.version, os: process.platform, cpu: cpus()[0]?.model },
  distinctContexts: { train: trainKeys.size, validation: new Set(valid.map(item => item.tokens.join(','))).size },
  runs
}, null, 2) + '\n');

