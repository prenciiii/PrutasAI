/**
 * Single-fruit mode: detection policies.
 *
 * Two interchangeable policies share one interface (Strategy pattern):
 *  - `unrestricted`     returns the detector output unchanged (baseline).
 *  - `fruit_restricted` keeps only classes allowed for the fruit, using
 *                       CROP_DISEASE_MATRIX (thesis Table 3.3.6) as data.
 * `createDetectionPolicy` is the factory. Pure functions only: no network,
 * no storage, no model calls, so it works offline.
 */
import {
  CROP_DISEASE_MATRIX,
  DISEASE_METADATA,
  isSupportedCrop,
  type DiseaseClassKey,
  type SupportedCrop,
} from '../config/cropMatrix';

export type PolicyMode = 'unrestricted' | 'fruit_restricted';

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  classKey: DiseaseClassKey;
  confidence: number;
  box: BoundingBox;
}

export interface PolicyInput {
  /** Fruit selected or confirmed for this scan. */
  fruit: string;
  detections: readonly Detection[];
  /** Fruit predicted by the fruit-match classifier, when available. */
  predictedFruit?: string;
}

export type PolicyResult =
  | { kind: 'ok'; mode: PolicyMode; detections: Detection[]; removed: Detection[] }
  | { kind: 'mismatch'; selected: SupportedCrop; predicted: string };

export type CropMatrix = Readonly<Record<string, readonly string[]>>;

export class InvalidDetectionInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidDetectionInputError';
  }
}

export interface DetectionPolicy {
  readonly mode: PolicyMode;
  apply(input: PolicyInput): PolicyResult;
}

class UnrestrictedPolicy implements DetectionPolicy {
  readonly mode = 'unrestricted' as const;

  apply(input: PolicyInput): PolicyResult {
    return { kind: 'ok', mode: this.mode, detections: [...input.detections], removed: [] };
  }
}

class FruitRestrictedPolicy implements DetectionPolicy {
  readonly mode = 'fruit_restricted' as const;

  constructor(private readonly matrix: CropMatrix) {}

  apply(input: PolicyInput): PolicyResult {
    const { fruit, detections, predictedFruit } = input;
    const allowed = Object.prototype.hasOwnProperty.call(this.matrix, fruit)
      ? this.matrix[fruit]
      : undefined;
    if (!allowed) {
      throw new InvalidDetectionInputError(`Unknown fruit: ${String(fruit)}`);
    }
    if (predictedFruit !== undefined && predictedFruit !== fruit) {
      return { kind: 'mismatch', selected: fruit as SupportedCrop, predicted: predictedFruit };
    }
    const kept: Detection[] = [];
    const removed: Detection[] = [];
    for (const d of detections) {
      if (!Object.prototype.hasOwnProperty.call(DISEASE_METADATA, d.classKey)) {
        throw new InvalidDetectionInputError(`Unknown class: ${String(d.classKey)}`);
      }
      (allowed.includes(d.classKey) ? kept : removed).push(d);
    }
    return { kind: 'ok', mode: this.mode, detections: kept, removed };
  }
}

export function createDetectionPolicy(
  mode: PolicyMode,
  matrix: CropMatrix = CROP_DISEASE_MATRIX,
): DetectionPolicy {
  switch (mode) {
    case 'unrestricted':
      return new UnrestrictedPolicy();
    case 'fruit_restricted':
      return new FruitRestrictedPolicy(matrix);
    default:
      throw new InvalidDetectionInputError(`Unknown policy: ${String(mode)}`);
  }
}

export { isSupportedCrop };
