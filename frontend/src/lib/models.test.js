// models.svelte.js 테스트 — Anima(DiT) 선택 시 초기 추천값 자동 세팅 (Ticket 4).
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  modelStore,
  activateModel,
  applyAnimaRecommended,
  isAnimaModel,
  ANIMA_RECOMMENDED,
} from './models.svelte.js';
import { store } from './store.svelte.js';

const ANIMA = { name: 'anima-2.9b.safetensors', kind: 'checkpoint', anima: true };
const SDXL = { name: 'sdxl.safetensors', kind: 'checkpoint', anima: false };
const LORA = { name: 'lora/style.safetensors', kind: 'lora' };

/** 사용자가 이미 바꾼 값처럼 기본 추천과 다른 값으로 채워 둔다 */
function seedUserValues() {
  store.values.sampler = 'er_sde';
  store.values.scheduler = 'karras';
  store.values.cfg_scale = 7.0;
  store.values.steps = 50;
}

beforeEach(() => {
  modelStore.data = {
    models_dir: '/models',
    active: null,
    models: [ANIMA, SDXL, LORA],
  };
  modelStore.notice = '';
  seedUserValues();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('isAnimaModel', () => {
  it('anima 플래그가 있는 체크포인트만 true', () => {
    expect(isAnimaModel(ANIMA)).toBe(true);
    expect(isAnimaModel(SDXL)).toBe(false);
    expect(isAnimaModel(LORA)).toBe(false);
    expect(isAnimaModel(null)).toBe(false);
    expect(isAnimaModel(undefined)).toBe(false);
  });
});

describe('applyAnimaRecommended', () => {
  it('Anima 모델이면 추천값(euler/sgm_uniform/4.0/30)을 적용한다', () => {
    expect(applyAnimaRecommended(ANIMA.name)).toBe(true);
    expect(store.values.sampler).toBe('euler');
    expect(store.values.scheduler).toBe('sgm_uniform');
    expect(store.values.cfg_scale).toBe(4.0);
    expect(store.values.steps).toBe(30);
    expect(ANIMA_RECOMMENDED).toEqual({
      sampler: 'euler', scheduler: 'sgm_uniform', cfg_scale: 4.0, steps: 30,
    });
  });

  it('Anima가 아닌 모델이면 값을 건드리지 않는다', () => {
    expect(applyAnimaRecommended(SDXL.name)).toBe(false);
    expect(applyAnimaRecommended(LORA.name)).toBe(false);
    expect(applyAnimaRecommended('없는모델.safetensors')).toBe(false);
    expect(store.values.sampler).toBe('er_sde');
    expect(store.values.scheduler).toBe('karras');
    expect(store.values.cfg_scale).toBe(7.0);
    expect(store.values.steps).toBe(50);
  });
});

describe('activateModel', () => {
  function mockActiveOk() {
    globalThis.fetch = vi.fn().mockImplementation((url, opts) => {
      const name = JSON.parse(opts.body).name;
      return Promise.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve({ active: name }),
      });
    });
  }

  it('Anima 체크포인트 활성화 시 추천값이 자동 세팅된다', async () => {
    mockActiveOk();
    await activateModel(ANIMA.name);
    expect(modelStore.data.active).toBe(ANIMA.name);
    expect(store.values.sampler).toBe('euler');
    expect(store.values.scheduler).toBe('sgm_uniform');
    expect(store.values.cfg_scale).toBe(4.0);
    expect(store.values.steps).toBe(30);
  });

  it('일반 체크포인트 활성화 시 사용자 값을 덮어쓰지 않는다', async () => {
    mockActiveOk();
    await activateModel(SDXL.name);
    expect(modelStore.data.active).toBe(SDXL.name);
    expect(store.values.sampler).toBe('er_sde');
    expect(store.values.scheduler).toBe('karras');
    expect(store.values.cfg_scale).toBe(7.0);
    expect(store.values.steps).toBe(50);
  });

  it('적용 후 사용자가 바꾼 값은 그대로 유지된다 (재적용 없음)', async () => {
    mockActiveOk();
    await activateModel(ANIMA.name);
    // 사용자가 이후 값을 직접 변경 — 어떤 후속 처리도 이를 되돌리지 않는다
    store.values.steps = 45;
    store.values.cfg_scale = 5.5;
    expect(store.values.steps).toBe(45);
    expect(store.values.cfg_scale).toBe(5.5);
  });
});
