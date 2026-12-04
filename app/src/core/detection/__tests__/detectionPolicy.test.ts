import {
  CROP_DISEASE_MATRIX,
  DISEASE_METADATA,
  SUPPORTED_CROPS,
  isValidClassForCrop,
  type DiseaseClassKey,
} from '../../config/cropMatrix';
import {
  InvalidDetectionInputError,
  createDetectionPolicy,
  type Detection,
} from '../detectionPolicy';

const ALL_CLASSES = Object.keys(DISEASE_METADATA) as DiseaseClassKey[];
const det = (classKey: DiseaseClassKey, confidence = 0.9): Detection => ({
  classKey,
  confidence,
  box: { x: 0, y: 0, width: 10, height: 10 },
});
const ALL = ALL_CLASSES.map(c => det(c));

function run(mode: 'unrestricted' | 'fruit_restricted', fruit: string, detections = ALL, predictedFruit?: string) {
  return createDetectionPolicy(mode).apply({ fruit, detections, predictedFruit });
}

describe('unrestricted policy (baseline)', () => {
  test('returns every detection unchanged', () => {
    const r = run('unrestricted', 'mango');
    expect(r).toEqual({ kind: 'ok', mode: 'unrestricted', detections: ALL, removed: [] });
  });
});

describe('fruit-restricted policy (proposed)', () => {
  test.each(SUPPORTED_CROPS.flatMap(crop => ALL_CLASSES.map(cls => [crop, cls] as const)))(
    '%s + %s agrees with the crop matrix',
    (crop, cls) => {
      const r = run('fruit_restricted', crop, [det(cls)]);
      if (r.kind !== 'ok') throw new Error('unexpected mismatch');
      expect(r.detections.length === 1).toBe(isValidClassForCrop(crop, cls));
    },
  );

  test('removes Black Spot on mango but keeps it on papaya', () => {
    const mango = run('fruit_restricted', 'mango', [det('black_spot')]);
    const papaya = run('fruit_restricted', 'papaya', [det('black_spot')]);
    expect(mango.kind === 'ok' && mango.detections).toHaveLength(0);
    expect(papaya.kind === 'ok' && papaya.detections).toHaveLength(1);
  });

  test('keeps Healthy for every fruit', () => {
    for (const crop of SUPPORTED_CROPS) {
      const r = run('fruit_restricted', crop, [det('healthy')]);
      expect(r.kind === 'ok' && r.detections).toHaveLength(1);
    }
  });

  test('preserves order and values, and splits kept from removed', () => {
    const dets = [det('scab', 0.3), det('anthracnose', 0.8), det('ring_spot', 0.5)];
    const r = run('fruit_restricted', 'mango', dets);
    if (r.kind !== 'ok') throw new Error('unexpected mismatch');
    expect(r.detections.map(d => d.confidence)).toEqual([0.3, 0.8]);
    expect(r.removed.map(d => d.classKey)).toEqual(['ring_spot']);
  });

  test('does not modify its input', () => {
    const dets = [...ALL];
    run('fruit_restricted', 'papaya', dets);
    expect(dets).toEqual(ALL);
  });

  test('handles empty input', () => {
    const r = run('fruit_restricted', 'mango', []);
    expect(r).toEqual({ kind: 'ok', mode: 'fruit_restricted', detections: [], removed: [] });
  });

  test('reports a mismatch when the classifier disagrees with the selected fruit', () => {
    const r = run('fruit_restricted', 'mango', ALL, 'papaya');
    expect(r).toEqual({ kind: 'mismatch', selected: 'mango', predicted: 'papaya' });
  });

  test('accepts a matching classifier prediction', () => {
    expect(run('fruit_restricted', 'mango', ALL, 'mango').kind).toBe('ok');
  });

  test('rejects an unknown fruit, including prototype keys', () => {
    expect(() => run('fruit_restricted', 'durian')).toThrow(InvalidDetectionInputError);
    expect(() => run('fruit_restricted', 'constructor')).toThrow(InvalidDetectionInputError);
  });

  test('rejects an unknown class', () => {
    const bad = { ...det('scab'), classKey: 'rust' as DiseaseClassKey };
    expect(() => run('fruit_restricted', 'mango', [bad])).toThrow(InvalidDetectionInputError);
  });

  test('uses the matrix as data: a new fruit needs no code change', () => {
    const policy = createDetectionPolicy('fruit_restricted', {
      ...CROP_DISEASE_MATRIX,
      guava: ['anthracnose', 'healthy'],
    });
    const r = policy.apply({ fruit: 'guava', detections: ALL });
    if (r.kind !== 'ok') throw new Error('unexpected mismatch');
    expect(r.detections.map(d => d.classKey)).toEqual(['anthracnose', 'healthy']);
  });
});

describe('factory', () => {
  test('builds both policies and rejects an unknown mode', () => {
    expect(createDetectionPolicy('unrestricted').mode).toBe('unrestricted');
    expect(createDetectionPolicy('fruit_restricted').mode).toBe('fruit_restricted');
    expect(() => createDetectionPolicy('nope' as never)).toThrow(InvalidDetectionInputError);
  });
});
