import { random } from './data.mjs';

export const vocabulary = 32;
const embedding = 8;
const width = 3 * embedding;
const hidden = 32;
const expertSize = width * hidden + hidden + hidden * width + width;
const embeddingSize = vocabulary * embedding;
const outputSize = width * vocabulary + vocabulary;

function softmax(logits) {
  const max = Math.max(...logits);
  const probabilities = logits.map(value => Math.exp(value - max));
  const sum = probabilities.reduce((a, b) => a + b, 0);
  return probabilities.map(value => value / sum);
}

function linear(weights, start, x, output) {
  const bias = start + x.length * output;
  const y = weights.slice(bias, bias + output);
  for (let i = 0; i < x.length; i++) {
    for (let j = 0; j < output; j++) y[j] += x[i] * weights[start + i * output + j];
  }
  return y;
}

function backward(weights, grad, start, x, dy) {
  const dx = new Float64Array(x.length);
  const bias = start + x.length * dy.length;
  for (let j = 0; j < dy.length; j++) grad[bias + j] += dy[j];
  for (let i = 0; i < x.length; i++) {
    for (let j = 0; j < dy.length; j++) {
      const index = start + i * dy.length + j;
      grad[index] += x[i] * dy[j];
      dx[i] += weights[index] * dy[j];
    }
  }
  return dx;
}

export class Model {
  constructor(experts, seed) {
    this.experts = experts;
    this.routerSize = (width + 1) * experts;
    this.router = embeddingSize + outputSize;
    this.expertStart = this.router + this.routerSize;
    this.total = this.expertStart + experts * expertSize;
    this.active = this.expertStart + expertSize;
    this.weights = new Float64Array(this.total);
    const shared = random(seed);
    for (let i = 0; i < this.router; i++) this.weights[i] = (shared() * 2 - 1) * 0.2;
    for (let j = 0; j < experts; j++) {
      const rng = random(seed + Math.imul(j + 1, 2654435761));
      for (let i = 0; i < width; i++) this.weights[this.router + i * experts + j] = (rng() * 2 - 1) * 0.2;
      for (let i = 0; i < expertSize; i++) {
        this.weights[this.expertStart + j * expertSize + i] = (rng() * 2 - 1) * 0.2;
      }
    }
    this.first = new Float64Array(this.total);
    this.second = new Float64Array(this.total);
    this.step = 0;
  }

  forward(tokens) {
    const x = new Float64Array(width);
    for (let i = 0; i < tokens.length; i++) {
      x.set(this.weights.subarray(tokens[i] * embedding, (tokens[i] + 1) * embedding), i * embedding);
    }
    const route = softmax(linear(this.weights, this.router, x, this.experts));
    let winner = 0;
    for (let j = 1; j < route.length; j++) if (route[j] > route[winner]) winner = j;
    const expert = this.expertStart + winner * expertSize;
    const h = linear(this.weights, expert, x, hidden).map(value => Math.max(0, value));
    const residual = linear(this.weights, expert + (width + 1) * hidden, h, width);
    const y = x.map((value, i) => value + route[winner] * residual[i]);
    const prediction = softmax(linear(this.weights, embeddingSize, y, vocabulary));
    return { x, route, winner, expert, h, residual, y, prediction };
  }

  train(batch, learningRate, balance) {
    const grad = new Float64Array(this.total);
    const samples = batch.map(item => this.forward(item.tokens));
    const load = new Float64Array(this.experts);
    for (const sample of samples) load[sample.winner] += 1 / batch.length;

    for (let i = 0; i < batch.length; i++) {
      const { x, route, winner, expert, h, residual, y, prediction } = samples[i];
      prediction[batch[i].target] -= 1;
      const dy = backward(this.weights, grad, embeddingSize, y, prediction);
      const gate = route[winner];
      const dr = dy.reduce((sum, value, j) => sum + value * residual[j], 0);
      const expectedLoad = route.reduce((sum, value, j) => sum + value * load[j], 0);
      const dRouter = route.map((p, j) =>
        dr * gate * (Number(j === winner) - p) + balance * this.experts * p * (load[j] - expectedLoad));
      const dRouteInput = backward(this.weights, grad, this.router, x, dRouter);
      const dh = backward(this.weights, grad, expert + (width + 1) * hidden, h, dy.map(value => value * gate));
      const dExpertInput = backward(this.weights, grad, expert, x, dh.map((value, j) => h[j] > 0 ? value : 0));
      for (let j = 0; j < width; j++) {
        const token = batch[i].tokens[Math.floor(j / embedding)];
        grad[token * embedding + j % embedding] += dy[j] + dRouteInput[j] + dExpertInput[j];
      }
    }

    this.step++;
    for (let i = 0; i < this.total; i++) {
      const g = grad[i] / batch.length;
      this.first[i] = 0.9 * this.first[i] + 0.1 * g;
      this.second[i] = 0.999 * this.second[i] + 0.001 * g * g;
      const m = this.first[i] / (1 - 0.9 ** this.step);
      const v = this.second[i] / (1 - 0.999 ** this.step);
      this.weights[i] -= learningRate * m / (Math.sqrt(v) + 1e-8);
    }
  }

  evaluate(data) {
    let nll = 0;
    const counts = Array(this.experts).fill(0);
    for (const { tokens, target } of data) {
      const { prediction, winner } = this.forward(tokens);
      nll -= Math.log(Math.max(prediction[target], 1e-30));
      counts[winner]++;
    }
    return { loss: nll / data.length, usage: counts.map(count => count / data.length) };
  }
}

