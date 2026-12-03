# SSD-GC-RL — 강화학습 기반 SSD 가비지 컬렉션의 희생 블록 선택과 수행 시점 결정

강화학습개론(2026년 2학기) 프로젝트. SSD 가비지 컬렉션(GC)의 **희생 블록 선택**과 **GC 수행 시점 결정**의 강화학습.
환경: Python 자체 구현 페이지 매핑 FTL 시뮬레이터(손계산 · 이론식 · 발표된 수치로 검증).

- 팀: 20232195 지상원(https://github.com/Sangwon8799) · 20211187 박찬영(https://github.com/pcycoding) — 역할 · 기여도(각 50%): 보고서 37 · 38쪽
- 저장소: https://github.com/Sangwon8799/SSD-GC-RL
- **보고서(PPT)**: [`docs/SSD-GC-RL_slides.pdf`](docs/SSD-GC-RL_slides.pdf) · 원본 [`docs/SSD-GC-RL_slides.pptx`](docs/SSD-GC-RL_slides.pptx)
- **학습된 모델**: [`models/`](models/) — https://github.com/Sangwon8799/SSD-GC-RL/tree/main/models
  (370판 · 판마다 검증 시드로 선택한 `best.pt` · `config.json` · 합 약 14.2 MB)

## 문제 정의

| 문제 | 상태 | 행동 | 보상 | 알고리즘 |
|---|---|---|---|---|
| 희생 블록 선택 — **최종 설계** | 장치 통계 7(닫힌 블록 유효 비율의 평균 · 흩어짐 · 거의 꽉 찬 블록의 몫 · GC 블록의 몫 · 직전 64번의 희생 u · WAF · 젊은 블록에 몰린 무효화의 몫) + 직전 β | 점수 (1 − u) × 나이^β ÷ u 의 β ∈ {0, 0.5, 1, 2} 선택 · **다음 GC 64번** 적용(β 0 = greedy · β 1 = cost-benefit) | −(64번 희생 블록 u 의 평균) | Double DQN · REINFORCE + 가치 기준선 · A2C · PPO(수업 6–9주차) |
| 희생 블록 선택 — 첫 설계(학습 실패 · 진단용 보존) | 후보 블록 8개 × 특징 8 + 장치 특징 4 | GC 마다 후보 8개 중 1개(greedy 순위 4 + cost-benefit 순위 4) | −(그 GC 의 희생 블록 u) | DQN · Double DQN · Dueling DQN · REINFORCE + 가치 기준선 |
| GC 수행 시점 | 빈 블록 수 · 유휴 경과 · 도착 간격 · 다음 희생 블록의 유효 비율 · 최근 포그라운드 GC | 대기 / 1블록 GC | −(요청 지연 합 + λ × 옮긴 블록 분량) | 표 Q-learning · DQN(시간 간격 할인) |

비교 기준: 규칙 5종(greedy · cost-benefit · FIFO · 무작위 · d-choices(8)) · 고정 β 4종 · 64번마다 무작위 β · 고정 번갈음(β 0 ↔ 1 · 0 ↔ 2) ·
「후보 중 무작위」(첫 설계) · 시점 규칙 (W, τ, W_e) 64개 · Bandit 5종(ε-greedy · UCB · Thompson · LinUCB · 할인율 0 의 DQN — 수업 5주차).

## 설치

```bash
python3 -m venv venv && . venv/bin/activate          # Python 3.12
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

GPU 불필요(신경망 가중치 수천 개 · 규칙 선택 한 판 CPU 코어 1개로 1–2분).

## 실행

```bash
python -m tests.test_ftl                 # 손계산 검사 다섯(몇 초)
python -m tests.test_prep                # 트레이스 변환기 손계산 검사
python scripts/validate_sim.py           # 시뮬레이터 검증 E0(이론식 · 발표된 수 · 불변식, 약 3분)
python scripts/validate_timing.py        # 시간 모형 검증(M/D/1)
python scripts/run_baselines.py          # 규칙 정책 E1
python scripts/run_cand_baselines.py     # 후보 중 무작위 · 학습 전 신경망

python scripts/run_rule_baselines.py     # 고정 β · 무작위 β · 번갈음

# 한 판 학습 — runs/<exp-id>/ 에 config · 학습 기록 · 검증 기록 · best.pt · model.pt · done.json
python scripts/train_rule.py --exp-id demo --algo dqn --workload hc90-10                     # 최종 설계(약 1–2분)
python scripts/train_rule.py --exp-id demo-ppo --algo ppo --workload hc90-10 --eval-stochastic 1 --lr 3e-4   # PPO(E8 설정)
python scripts/train_rule.py --exp-id demo-a2c --algo a2c --workload hc90-10 --eval-stochastic 1 --nstep 16   # A2C(E8 설정)
python scripts/train_rule.py --exp-id demo-ucb --algo ucb --workload hc90-10                 # Bandit(--algo eps · ucb · ts · linucb)
python scripts/train_rule.py --exp-id demo-g0 --algo dqn --gamma 0 --workload hc90-10        # 할인율 0 의 DQN(컨텍스추얼 Bandit)
#   위 명령 공통: 끝에 --decisions 64000 을 붙이면 예산 1/6 의 짧은 확인용 판(1분 미만)
python scripts/train.py --exp-id demo-d --algo reinforce --workload hc80-20 --continuing 1 --gamma 0.999 --bootstrap 1 --eval-stochastic 1   # 첫 설계
python scripts/train_timing.py --exp-id demo-t --algo tabq --lam 3000 --gamma 0.9995 --steps 2000000                                          # 시점
python scripts/trace_rule.py runs/demo   # 학습한 에이전트가 64번마다 고른 β 와 희생 블록
```

## 전체 실험 재현

```bash
python scripts/experiments.py                                  # queues/rule.json · direct.json · timing.json · tune.json
python scripts/run_queue.py --queue queues/rule.json --parallel 2     # E2 · E3 · E4 · E7 용(규칙 고르기)
python scripts/run_queue.py --queue queues/direct.json --parallel 1   # E2a 첫 설계(할인율 · 다섯 워크로드)
python scripts/run_queue.py --queue queues/timing.json --parallel 1   # E6 시점
python scripts/run_queue.py --queue queues/tune.json --parallel 2     # E8 설정 탐색(튜닝 시드 10 · 11)
python scripts/pick_tuned.py                                   # 검증 WAF 로 PPO · A2C 설정 선택 → queues/class.json
python scripts/run_queue.py --queue queues/class.json --parallel 2    # E8(A2C · PPO) · E9(Bandit 5종)
python scripts/switch_rate.py                                  # 학습된 정책의 β 전환 비율(교대 여부)
python scripts/eval_transfer_rule.py                           # E5 일반화
python scripts/eval_combined.py                                # E7 합치기
python scripts/switch_horizon.py hc80-20                       # 규칙을 바꾼 이득이 오는 시간
python scripts/pergc_rules.py hc90-10                          # 고정 규칙의 희생 블록 통계
python scripts/plot_results.py                                 # results/figures/*.png · results/summary/*.csv
```

- 실행기: 완료 판 재실행 없음 · 중단 판은 체크포인트에서 재개.
- 시드: 학습 0–4 · 검증 9000+s · 9500+s(체크포인트 선택) · 시험 100–104(성적 전용 — 학습 · 선택에 미사용) · E8 설정 탐색 10 · 11.
- 실행기의 새 판 시작 조건: 1분 부하 8 미만 · 가용 메모리 3 GB 이상(`--min-avail-gb`).
- 신뢰구간: 시드 5개 평균의 t 분포 95% 구간.

## 결과

수치 출처: `results/` · `runs/*/done.json`(시험 시드 100–104 · 에이전트 = 학습 시드 5개 평균 ± 95% 신뢰구간).

### E2 — 규칙 성향 β 를 64번마다 선택하는 에이전트(OP 14%)

| 워크로드 | β 0 = greedy | β 1 = cost-benefit | 최선의 고정 규칙 | 같은 비율 무작위 | 고정 번갈음(우수한 쪽) | DQN | REINFORCE | DQN(5종 혼합 학습) |
|---|---|---|---|---|---|---|---|---|
| uniform | 4.309 | 4.353 | β 0 = greedy 4.309 | 4.302 | 4.325 | 4.302 ± 0.003 | 4.303 ± 0.003 | 4.339 ± 0.046 |
| hc80-20 | 4.445 | 3.934 | β 1 = cost-benefit 3.934 | 3.857 | 3.775 | 3.786 ± 0.029 | 3.855 ± 0.014 | 3.824 ± 0.045 |
| hc90-10 | 4.547 | 2.862 | β 1 = cost-benefit 2.862 | 2.835 | 2.629 | 2.629 ± 0.009 | 2.733 ± 0.028 | 2.635 ± 0.022 |
| zipf1.0 | 4.328 | 3.357 | β 0.5 3.351 | 3.279 | 3.343 | 3.215 ± 0.015 | 3.300 ± 0.029 | 3.388 ± 0.246 |
| shift90-10 | 4.514 | 3.026 | β 1 = cost-benefit 3.026 | 2.944 | 2.829 | 2.784 ± 0.025 | 2.912 ± 0.022 | 2.815 ± 0.014 |

- 쓰기 집중 워크로드 4종: DQN 의 WAF 가 최선의 고정 규칙 대비 3.8–8.1% 감소 · uniform: greedy 선택 · greedy 와 같은 WAF.
- 학습된 정책: 「저비용 회수(β 0)」 ↔ 「cold 블록 정리(β 1 · 2)」의 64번 단위 교대(`scripts/trace_rule.py`) · 같은 β 비율의 순서 없는 혼합(`results/baselines/mix.csv`) 시 이득의 47–88% 소실 — 이득의 핵심은 선택 순서 · 그 순서를 옮긴 고정 번갈음 ≈ 에이전트.
- 첫 설계(GC 마다 후보 8개 중 선택 · `scripts/train.py`): 학습 실패 — 학습한 에이전트의 WAF 가 「후보 중 무작위」보다 높음.

### E3 · E4 — hyperparameter · 절제(5종 혼합 학습 DQN · 학습 시드 3개 · 5종 평균 WAF)

| 설정 | 평균 WAF |
|---|---|
| 기본(γ 0.9 · M 64 · 상태 11 · β 4종 · 시드 5개) | 3.400 |
| 할인율 0 | 3.643 |
| 할인율 0.5 | 3.543 |
| 할인율 0.99 | 3.385 |
| 묶음 4번(M = 4) | 3.551 |
| 묶음 8번(M = 8) | 3.466 |
| 묶음 16번(M = 16) | 3.325 |
| M = 16 · 지평 맞춤(γ 0.974) | 3.343 |
| 묶음 256번(M = 256) | 3.497 |
| 상태 없음(모두 0) | 3.567 |
| 직전 β 만 | 3.385 |
| − 유효 비율 분포 3종 | 3.375 |
| − 무효화 쏠림 | 3.389 |
| 규칙 2종(β 0 · 1)만 | 3.368 |

- 할인율 0 · 0.5: 「현재 비용이 큰 정리」의 선택 불가 → WAF 증가 · 묶음 길이: M = 16 이 64 보다 우수 · 256 은 열위.
- 상태 전체 제거: 한 규칙에 고착 → 성능 저하 · 직전 β 하나만으로 전체 상태와 거의 같은 성능 — 상태 특징의 기여 미확인.

### E5 — 재학습 없는 일반화

| 평가 조건 | β 0 | β 1(CB) | 무작위 β | 0 ↔ 1 번갈음 | 0 ↔ 2 번갈음 | DQN(hc90-10 · OP 14% 학습) | DQN(5종 혼합 학습) |
|---|---|---|---|---|---|---|---|
| zipf0.8 — 미학습 워크로드 | 4.447 ± 0.016 | 4.121 ± 0.019 | 4.132 ± 0.031 | 4.120 ± 0.022 | 4.147 ± 0.023 | **4.100 ± 0.049** | 4.103 ± 0.020 |
| hc95-5 — 미학습 워크로드 | 4.383 ± 0.053 | 2.022 ± 0.047 | 1.874 ± 0.064 | **1.808 ± 0.023** | 1.934 ± 0.012 | 1.816 ± 0.016 | 2.016 ± 0.307 |
| hc90-10 · OP 7% | 7.735 ± 0.043 | 5.219 ± 0.022 | 4.863 ± 0.089 | 4.602 ± 0.051 | **4.531 ± 0.038** | 4.830 ± 0.343 | 4.837 ± 0.491 |
| hc90-10 · OP 28% | 2.809 ± 0.025 | 1.833 ± 0.011 | 1.796 ± 0.079 | 1.760 ± 0.008 | **1.750 ± 0.011** | 1.778 ± 0.039 | 1.759 ± 0.022 |

### E6 — GC 시점(OP 28% · hc80-20 · 평균 지연 / 99 백분위 / WAF)

| 정책 | 평균 지연(ms) | 99 백분위(ms) | 99.9 백분위(ms) | WAF | 시드 |
|---|---|---|---|---|---|
| 포그라운드만 | 21.94 | 77.8 | 100.2 | 2.711 | 평가 5 |
| 규칙 W 8 · τ 2 · W_e 4 | 2.09 | 14.8 | 36.3 | 2.767 | 평가 5 |
| 규칙 W 12 · τ 2 · W_e 5 | 1.34 | 8.0 | 23.7 | 2.874 | 평가 5 |
| 규칙 W 6 · τ 2 · W_e 3 | 3.90 | 46.4 | 72.3 | 2.727 | 평가 5 |
| DQN · λ 300 | 4.08 ± 3.20 | 42.1 ± 18.1 | 65.0 ± 22.1 | 3.072 ± 0.880 | 학습 5 |
| DQN · λ 3,000 | 16.03 ± 3.74 | 71.3 ± 7.6 | 97.0 ± 9.7 | 2.711 ± 0.005 | 학습 5 |
| 표 Q · λ 300 | 3.92 ± 3.72 | 38.5 ± 17.1 | 63.0 ± 18.2 | 2.753 ± 0.039 | 학습 5 |
| 표 Q · λ 1,000 | 4.80 ± 1.76 | 46.5 ± 10.4 | 70.8 ± 9.8 | 2.742 ± 0.039 | 학습 5 |
| 표 Q · λ 3,000 | 6.16 ± 2.06 | 50.9 ± 8.5 | 76.3 ± 9.9 | 2.724 ± 0.024 | 학습 5 |
| 표 Q · λ 10,000 | 5.30 ± 1.25 | 47.8 ± 6.0 | 71.2 ± 8.6 | 2.754 ± 0.103 | 학습 5 |

- 표 Q-learning · DQN: 유휴 시간의 선제 GC 학습 · 규칙(W · τ · W_e 64개)의 경계선 대비 우위 없음 · 시점 DQN: 보상 배율 0.01 에서 「GC 미수행」으로 붕괴 → 0.00001 로 수정.

### E7 — 희생 블록 정책 × 시점 정책

| 희생 블록 정책 | GC 시점 정책 | 평균 지연(ms) | 99 백분위(ms) | WAF |
|---|---|---|---|---|
| greedy | 포그라운드만 | 21.94 ± 1.81 | 77.8 ± 7.6 | 2.711 ± 0.008 |
| greedy | 규칙 W 8 · τ 2 · W_e 4 | 2.09 ± 0.24 | 14.8 ± 8.7 | 2.767 ± 0.008 |
| greedy | 표 Q(λ 3,000) | 6.22 ± 2.24 | 48.1 ± 8.5 | 2.724 ± 0.016 |
| cost-benefit | 포그라운드만 | 11.22 ± 0.20 | 41.8 ± 1.4 | 2.325 ± 0.012 |
| cost-benefit | 규칙 W 8 · τ 2 · W_e 4 | 1.40 ± 0.13 | 8.3 ± 0.2 | 2.430 ± 0.013 |
| cost-benefit | 표 Q(λ 3,000) | 11.22 ± 0.20 | 41.8 ± 1.4 | 2.325 ± 0.012 |
| 규칙 선택 DQN | 포그라운드만 | 16.14 ± 2.76 | 116.1 ± 44.1 | 2.288 ± 0.008 |
| 규칙 선택 DQN | 규칙 W 8 · τ 2 · W_e 4 | 2.26 ± 1.04 | 36.0 ± 30.5 | 2.376 ± 0.009 |
| 규칙 선택 DQN | 표 Q(λ 3,000) | 16.15 ± 3.05 | 126.0 ± 55.8 | 2.286 ± 0.019 |

- greedy 와 함께 학습한 표 Q 시점 에이전트: 희생 블록 정책 변경 시 유휴 GC 중단 — 「다음 희생 블록 u」가 학습 중 미방문 칸(u < 0.5)으로 이동(`scripts/timing_state_shift.py` · `results/combined/state_shift.csv`).

### E8 — 수업 알고리즘 확장: A2C(8주차) · PPO(9주차)

E2 와 같은 MDP · 예산(GC 40만 번) · 학습 / 검증 / 시험 시드 — 알고리즘만 변경(학습 시드 5개 평균 ± 95% 신뢰구간).

| 워크로드 | 최선의 고정 규칙 | 무작위 β | 고정 번갈음 | DQN | REINFORCE | A2C | PPO |
|---|---|---|---|---|---|---|---|
| uniform | β 0 = greedy · 4.309 | 4.341 | 4.325 | 4.302 ± 0.003 | 4.303 ± 0.003 | 4.305 ± 0.004 | 4.307 ± 0.004 |
| hc80-20 | β 1 = cost-benefit · 3.934 | 3.862 | 3.775 | 3.786 ± 0.029 | 3.855 ± 0.014 | 3.865 ± 0.018 | 3.818 ± 0.014 |
| hc90-10 | β 1 = cost-benefit · 2.862 | 2.698 | 2.629 | 2.629 ± 0.009 | 2.733 ± 0.028 | 2.662 ± 0.037 | 2.659 ± 0.040 |
| zipf1.0 | β 0.5 · 3.351 | 3.378 | 3.343 | 3.215 ± 0.015 | 3.300 ± 0.029 | 3.287 ± 0.044 | 3.220 ± 0.010 |
| shift90-10 | β 1 = cost-benefit · 3.026 | 2.885 | 2.829 | 2.784 ± 0.025 | 2.912 ± 0.022 | 2.921 ± 0.030 | 2.876 ± 0.057 |

- 설정: PPO — T 50 · K 10 · ε 0.2 · λ 0.95 · Adam 3e-4 · 배치 전체 · 가치 손실 계수 0.5 · 엔트로피 0.01 · A2C — n = 16 걸음마다 갱신 · 행위자 · 비평자 Adam 1e-3 · 엔트로피 0.01 · 수업 · 논문 값에서 한 요소씩 바꾼 탐색 10종(튜닝 시드 10 · 11 · 워크로드 2종 · 검증 WAF 기준 선택 — `scripts/pick_tuned.py` · `results/summary/e8_tuning.csv`).
- 최선의 고정 규칙 대비 WAF 감소(쓰기 집중 4종): DQN 3.8–8.1% · PPO 2.9–7.1% · A2C 1.8–7.0% · REINFORCE 1.5–4.5%.
- DQN 대비 95% 신뢰구간(쓰기 집중 4종): PPO 우위 0 · 중첩 3 · 열위 1 · A2C 우위 0 · 중첩 1 · 열위 3 — 평균 기준 DQN 미만: PPO 0종 · A2C 0종 · 고정 번갈음 미만: DQN 2종 · PPO 1종 · A2C 1종 · REINFORCE 1종.
- 연속한 두 묶음의 β 전환 비율(1 = 완전 교대 · 쓰기 집중 4종 평균 · `scripts/switch_rate.py` · `results/summary/e8_switch_rate.csv`): DQN 0.98 · REINFORCE 0.68 · A2C 0.68 · PPO 0.93 · 같은 비율의 무작위 혼합 0.52–0.63.
- 학습 종료 시점 정책의 WAF: `results/summary/e8_class_final_waf.csv`.
- 검증 WAF 최선값의 1% 이내 최초 도달 결정 수(중앙값): DQN 96,000 · REINFORCE 128,000 · A2C 64,000 · PPO 160,000.
- PPO 학습 진단(hc90-10 · 에피소드마다 기록한 entropy · kl · clip_frac · value_loss 의 요약 `results/summary/e8_ppo_diag.csv`): 엔트로피 1.37 → 0.15 · KL 최댓값 0.013 · 잘린 몫 0.00 → 0.002.

### E9 — Bandit 비교: 상태 · 할인의 기여(5주차)

같은 선택 문제(팔 = β 4종 · 한 번 당기기 = GC 64번 · 보상 = 1 − 평균 u)의 Bandit 풀이 — 상태 없는 Bandit 3종 · 컨텍스추얼 Bandit 2종(LinUCB · 할인율 0 의 DQN) · E2 와 같은 예산 · 시드 · 검증 선택(학습 시드 5개 평균).

| 워크로드 | 최선의 고정 규칙 | 무작위 β | 고정 번갈음 | ε-greedy | UCB | Thompson | LinUCB | DQN(γ 0) | DQN(γ 0.9) | PPO(γ 0.9) |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 4.309 | 4.341 | 4.325 | 4.309 | 4.309 | 4.309 | 4.309 | 4.302 | 4.302 | 4.307 |
| hc80-20 | 3.934 | 3.862 | 3.775 | 4.082 | 4.445 | 3.980 | 4.444 | 4.447 | 3.786 | 3.818 |
| hc90-10 | 2.862 | 2.698 | 2.629 | 3.375 | 4.547 | 3.375 | 4.549 | 3.619 | 2.629 | 2.659 |
| zipf1.0 | 3.351 | 3.378 | 3.343 | 3.351 | 4.328 | 3.351 | 3.702 | 3.348 | 3.215 | 3.220 |
| shift90-10 | 3.026 | 2.885 | 2.829 | 3.233 | 4.514 | 3.192 | 3.493 | 3.239 | 2.784 | 2.876 |

- 상태 없는 Bandit: 굳힌 정책 = 고정 규칙 하나 → 최선의 고정 규칙 초과 불가 · 학습 종료 시점 추정값 최대 팔(60판 · 쓰기 집중 4종): β 0 33판 · β 0.5 27판.
- 할인 없는 학습기 5종(쓰기 집중 4종 20칸): 최선의 고정 규칙 미만 1칸 · 고정 번갈음 미만 0칸.
- 같은 DQN 의 할인율 0 → 0.9(신경망 · 상태 · 탐험 동일): WAF hc80-20 4.447 → 3.786 · hc90-10 3.619 → 2.629 · zipf1.0 3.348 → 3.215 · shift90-10 3.239 → 2.784 — 4.0–27.4% 감소(학습 종료 시점 정책 기준 14.2–41.8% 감소) = 장기 신용 할당의 기여.
- WAF 변화의 분해(상태 없는 Bandit 대비 · 양수 = 감소): 상태 추가 −8.4 ~ +7.7% · 할인(γ 0.9) 추가 +8.4 ~ +38.6%.
- Bandit 의 추정 보상과 단독 사용 시 실제 보상의 괴리(아래 표 · `results/summary/e9_bandit_q.csv`): hc90-10 에서 단독 사용 시 최선인 β 1(실제 보상 0.349)에 대한 UCB 의 추정 보상 0.275(4개 팔 중 3위) — 정리 규칙의 간헐적 선택 시 비용만 귀속.

| 워크로드 | 규칙 | ε-greedy 의 추정 보상 | UCB 의 추정 보상 | Thompson 의 추정 보상 | 선택 비율(셋의 평균) | 단독 사용 시 실제 보상(1 ÷ WAF) | 단독 사용 시 WAF |
|---|---|---|---|---|---|---|---|
| hc90-10 | β 0 | 0.322 | 0.355 | 0.317 | 44% | 0.220 | 4.547 |
| hc90-10 | β 0.5 | 0.321 | 0.314 | 0.314 | 47% | 0.324 | 3.082 |
| hc90-10 | β 1 | 0.203 | 0.275 | 0.211 | 6% | 0.349 | 2.862 |
| hc90-10 | β 2 | 0.130 | 0.139 | 0.139 | 2% | 0.332 | 3.015 |
| zipf1.0 | β 0 | 0.296 | 0.306 | 0.274 | 33% | 0.231 | 4.328 |
| zipf1.0 | β 0.5 | 0.305 | 0.280 | 0.287 | 58% | 0.298 | 3.351 |
| zipf1.0 | β 1 | 0.210 | 0.225 | 0.205 | 6% | 0.298 | 3.357 |
| zipf1.0 | β 2 | 0.153 | 0.156 | 0.159 | 3% | 0.267 | 3.741 |

- 검증 선택 정책 · 학습 종료 시점 정책 · 학습 중 WAF: `results/summary/e9_bandit_waf.csv`.

### 학습 시간

학습 판 375개 + 시범 35개 · CPU 코어 1개 기준 합 약 14.3시간 · 규칙 선택 한 판 1–3분 · 시점 한 판 4–12분 · GPU 없음.

그래프: `python scripts/plot_results.py` → `results/figures/`.

## 수업 내용과의 대응

강화학습개론 주차별 개념이 프로젝트에 적용된 위치.

| 주차 | 수업 개념 | 프로젝트 적용 | 코드 |
|---|---|---|---|
| 1–2 | MDP · 리턴 · 할인율 · 벨만 방정식 | 두 문제의 MDP 정식화(state · action · reward · γ) · WAF = 1 ÷ (1 − u) 로부터의 보상 설계 | `ssdgc/rule_env.py` · `ssdgc/timing_env.py` |
| 3–4 | 몬테카를로 리턴 · TD · Q-learning | REINFORCE 의 reward-to-go(몬테카를로) · GC 시점 표 Q-learning(γ^Δt TD 타깃) | `ssdgc/agents/rule_agents.py` · `ssdgc/agents/timing_agents.py` |
| 5 | Multi-Armed Bandit · ε-greedy · UCB · Thompson · 컨텍스추얼 Bandit | 같은 선택 문제의 Bandit 풀이 5종 — 상태 · 할인의 기여 분해(E9) | `ssdgc/agents/rule_bandits.py` |
| 6 | DQN · 재현 버퍼 · 타깃 네트워크 · Double / Dueling DQN | 규칙 선택 Double DQN(E2) · 첫 설계의 DQN · Dueling DQN(E2a) | `ssdgc/agents/rule_agents.py` · `ssdgc/agents/dqn.py` |
| 7 | 정책 경사 · REINFORCE · reward-to-go · 기준선 | REINFORCE + 가치 기준선(E2) · 확률 정책 그대로의 평가 | `ssdgc/agents/rule_agents.py` |
| 8 | Actor-Critic · 어드밴티지 · A2C · n-단계 리턴 | A2C — n-단계 리턴의 어드밴티지 · 행위자 · 비평자 분리(E8) | `ssdgc/agents/rule_ac.py` |
| 9 | 대리 목적 · 잘린 목적 · GAE · PPO | PPO — 확률 비율 · 잘린 목적 · GAE(λ) · K 에포크 재사용(E8) | `ssdgc/agents/rule_ac.py` |
| 10 | 문제의 MDP 화(상태 · 행동 · 절단 · γ) · 보상의 크기 · 디버깅의 네 수 · 시드 · 95% 신뢰구간 · 공정한 비교 | 절단(연속 과제)의 부트스트랩 · 보상 상수 차감 · 무작위 정책 대조 · PPO 진단 네 수 기록 · 같은 예산 · 시드 분리 · 튜닝 시드 분리 | `scripts/train_rule.py` · `scripts/pick_tuned.py` |
| 11–15 | 모방 학습 · 오프라인 강화학습 · 역강화학습 · RLHF · RLVR | 미적용 — 온라인 상호작용이 가능한 시뮬레이터 환경 · 향후 과제(기록된 GC 로그 기반 오프라인 학습)로 제시 | — |

## 학습된 모델

링크: https://github.com/Sangwon8799/SSD-GC-RL/tree/main/models

- 내용: 판마다 검증 시드로 선택한 체크포인트(`best.pt`) · 설정(`config.json`) · 평가 기록(`done.json` · `eval_log.csv`) — 370판 · 파일 1450개 · 합 약 14.2 MB.
- 수령: `git clone` 또는 GitHub **Code → Download ZIP**(저장소와 함께).
- 판 이름: `<실험>-<알고리즘>-<워크로드 또는 설정>-s<학습 시드>`(예: `r2-dqn-hc90-10-s0` = E2 · Double DQN · hc90-10 · 학습 시드 0 · `r3-dqn-gamma0.5-pool-s1` = E3 · 할인율 0.5 · 5종 혼합 학습 · 시드 1 · `r8-ppo-zipf1.0-s2` = E8 · PPO · `r8t-ppo-K3-hc90-10-s10` = E8 설정 탐색 · `r9-ucb-hc80-20-s0` = E9 · UCB Bandit).
- 불러오기(저장소 최상위):

```python
import json, torch, sys
sys.path.insert(0, "scripts")
from train_rule import build                      # 첫 설계의 판은 train.build_agent
from ssdgc.rule_env import RuleAgentPolicy
from ssdgc.env import run_policy
run = "models/r2-dqn-hc90-10-s0"                  # 다른 판도 같은 꼴(r2 · r3 · r4 · r7 · r8 · r9 = 최종 설계)
cfg = json.load(open(f"{run}/config.json"))
agent = build(cfg)
agent.load_state_dict(torch.load(f"{run}/best.pt", weights_only=False))
pol = RuleAgentPolicy(agent, cfg["M"], stochastic=bool(cfg["eval_stochastic"]), acts=cfg["acts"], drop=cfg["drop"])
print(run_policy(pol, "hc90-10", seed=100)["waf"])
```

## 데이터 출처

- 합성 워크로드 5종(uniform · hc80-20 · hc90-10 · zipf1.0 · shift90-10): 코드의 난수 시드 기반 생성 · 외부 데이터 미사용.
- 공개 블록 트레이스(MSR Cambridge, SNIA IOTTA 저장소): 입력 경로(`scripts/prep_msr.py` → `ssdgc.workloads.Replay`)는 코드에 유지 · 내려받기의 개인 정보 등록 요구로 이번 실험에는 미사용 · 트레이스 파일 미수록.
- 시뮬레이터 검증의 발표된 수치: Xiang · Kurkoski, 「An Improved Analytical Expression for Write Amplification in NAND Flash」(arXiv:1110.4245)의 greedy 시뮬레이션 값.

## 생성형 AI 활용 범위

- AI(Claude) 수행: 명세서 해석 · 문제 설계 · 실험 계획 · 시뮬레이터 · 환경 · 에이전트 · 실험 실행 · 그래프 · 보고서(PPT) 초안.
- 강화학습 부분(재현 버퍼 · DQN 손실 · REINFORCE · A2C · PPO · Bandit · 표 Q-learning): PyTorch 텐서 · NumPy 배열 연산으로 직접 구현 · Stable-Baselines 등
  강화학습 라이브러리 · 공개 저장소 코드 미사용(명세서 8쪽 「코드는 직접 구현하여 표절이 되지 않도록」).
- 팀 수행: 결과 검토 · 코드 직접 열람과 검증(명세서 8쪽 「AI 로 한 코딩은 … 반드시 코드를 직접 보고 검증」). 검증 위치:

| 항목 | 위치(파일:줄) | 확인 항목 |
|---|---|---|
| 쓰기 한 번 · 무효화 | `ssdgc/ftl.py:128` | 옛 물리 페이지 무효화 → 새 위치 기록 → 빈 블록 2개 미만 시 GC 호출 |
| GC 한 번 | `ssdgc/ftl.py:146` | 닫힌 블록만의 선택 · 유효 페이지만의 복사 · 지운 블록의 빈 목록 반환 |
| 일관성 검사 | `ssdgc/ftl.py:190` | 매핑 ↔ 역매핑 ↔ 유효 수 ↔ 빈 목록의 상호 일치 검사 항목 |
| WAF 계산 | `ssdgc/env.py:237` | 1 + (측정 구간 복사 페이지) ÷ (측정 구간 호스트 쓰기) · 예열 구간 제외 |
| greedy · cost-benefit 식 | `ssdgc/policies.py:18` | (1 − u) × 나이 ÷ 2u 의 나이 = 블록이 닫힌 뒤 경과 시간 |
| 최종 설계 — β 규칙 | `ssdgc/rule_env.py:30` | β 0 = greedy(동률 시 오래된 블록) · 그 밖은 (1 − u) × 나이^β ÷ u 의 최댓값 |
| 최종 설계 — 64번 묶음 · 보상 | `ssdgc/rule_env.py:72` | 선택한 β 의 GC 64번 적용 · 복사 페이지 · 호스트 쓰기 집계 |
| 최종 설계 — 상태 11 | `ssdgc/rule_env.py:41` | 닫힌 블록 통계 · 직전 64번의 u · WAF · 무효화 쏠림 · 직전 β 표시 |
| 최종 설계 — 환경 한 걸음 | `ssdgc/rule_env.py:133` | 보상 = −(64번 평균 u) · 에피소드 50걸음 절단(장치는 연속 사용) |
| 최종 설계 — Double DQN | `ssdgc/agents/rule_agents.py:61` | 행동 선택은 메인 신경망 · 값은 타깃 신경망 · Huber 손실 · 200걸음마다 타깃 복사 |
| 최종 설계 — REINFORCE | `ssdgc/agents/rule_agents.py:122` | 잘린 꼬리 부트스트랩 · reward-to-go · 기준선 detach · 엔트로피 |
| 최종 설계 — 학습 · 평가 | `scripts/train_rule.py:125` | 검증 시드 기반 best.pt 선택 · 시험 시드 100–104 측정 · REINFORCE 의 평가 방식 |
| A2C — n-단계 리턴 · 갱신 | `ssdgc/agents/rule_ac.py:72` | 끝 상태 가치로 부트스트랩한 n-단계 리턴 · 어드밴티지 detach · 행위자 · 비평자 개별 갱신 |
| PPO — GAE · 잘린 목적 | `ssdgc/agents/rule_ac.py:111` | 옛 정책의 로그 확률 · 가치의 갱신 전 1회 계산 · GAE 점화식 · 잘린 목적의 두 항 최솟값 · K 에포크 |
| Bandit — ε-greedy · UCB · Thompson | `ssdgc/agents/rule_bandits.py:52` | 표본 평균 Q · UCB 보너스 √(2 ln t ÷ N) · Beta 갱신 · 평가 시 탐험 없는 최대 팔 |
| Bandit — LinUCB | `ssdgc/agents/rule_bandits.py:104` | 팔마다 릿지 회귀 · 신뢰 폭 · Sherman–Morrison 갱신 |
| E8 설정 고르기 | `scripts/pick_tuned.py:32` | 검증 WAF(best_val)만 사용 · 튜닝 시드(10 · 11)와 본 실험 시드(0–4)의 분리 |
| 첫 설계 — 후보 집합 | `ssdgc/env.py:36` | greedy 순위 4 + cost-benefit 순위 4 · 중복 시 다음 순위 보충 |
| 첫 설계 — 상태 특징 12 | `ssdgc/env.py:69` | 후보 특징 8 · 장치 특징 4 |
| 첫 설계 — 보상과 결정 시점 | `ssdgc/env.py:198` | 보상 = −(옮긴 페이지 ÷ 64) · 다음 GC 필요 시점까지 쓰기 계속 |
| 첫 설계 — 보상 가운데 맞추기 | `scripts/train.py:103` | greedy 300번 평균 u 의 상수 차감(최적 정책 불변) |
| 첫 설계 — 점수 신경망 | `ssdgc/agents/dqn.py:26` | 후보마다 같은 MLP(12 → 64 → 64 → 1) |
| 첫 설계 — Dueling 신경망 | `ssdgc/agents/dqn.py:44` | Q = V + A − 평균 A · V 의 입력 = 장치 특징과 후보의 평균 · 최댓값 |
| 첫 설계 — DQN 손실 | `ssdgc/agents/dqn.py:169` | 행동 선택은 메인 · 값은 타깃 · Huber 손실 · 500걸음마다 타깃 복사 |
| 첫 설계 — REINFORCE | `ssdgc/agents/reinforce.py:71` | reward-to-go · 기준선 detach · 어드밴티지 정규화 · 엔트로피 항 |
| 첫 설계 — 체크포인트 고르기 | `scripts/train.py:132` | 검증 시드(9000+ · 9500+)와 시험 시드(100–104)의 분리 |
| 시점 환경 · 보상 | `ssdgc/timing_env.py:92` | 대기 · 즉시 GC 두 행동 · 보상 = −(지연 합 + λ × 복사 ÷ 64) × 0.01 · dt_ms |
| 시간 간격 할인 | `ssdgc/agents/timing_agents.py:54` | 타깃 = r + γ^Δt × max Q(s′) |
| 규칙 정책(시점) | `ssdgc/timing_env.py:135` | 같은 관측 기반 (W, τ, W_e) 규칙 · 에이전트와 같은 결정 시점 |
| 이론식 | `ssdgc/theory.py:19` | u = exp(−α(1 − u)) 의 0 이 아닌 근의 이분법 풀이 · 순수 무작위 α/(α − 1) |
| 손계산 검사 | `tests/test_ftl.py:59` | 손계산 사례의 수(WAF = 13/12)의 단언 포함 |

## 디렉터리

```
ssdgc/            시뮬레이터(ftl.py) · 규칙 정책 · 워크로드 · 이론식 · 환경(rule_env.py 최종 · env.py 첫 설계 · timing_env.py) · 시간 모형
ssdgc/agents/     규칙 고르기(rule_agents.py — DQN · REINFORCE · rule_ac.py — A2C · PPO · rule_bandits.py — Bandit) · 첫 설계 DQN 계열(dqn.py) · REINFORCE(reinforce.py) · 시점 에이전트(timing_agents.py)
scripts/          검증 · 기준 · 학습 · 실험 대기열 · 평가 · 그래프
tests/            손계산 검사
results/          검증 · 기준 · 요약 CSV · 그래프
models/           학습된 모델(best.pt · config.json)
```
