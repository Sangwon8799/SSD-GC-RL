# SSD-GC-RL — 강화학습 기반 SSD 가비지 컬렉션의 희생 블록 선택과 수행 시점 결정

강화학습개론(2026년 2학기) 프로젝트. SSD 가비지 컬렉션(GC)의 **희생 블록 선택**과 **GC 수행 시점 결정**의 강화학습.
환경: Python 자체 구현 페이지 매핑 FTL 시뮬레이터(손계산 · 이론식 · 발표된 수치로 검증).

- 팀: 20232195 지상원(https://github.com/Sangwon8799) · 20211187 박찬영(https://github.com/pcycoding) — 역할 · 기여도(각 50%): 보고서 39 · 40쪽
- 저장소: https://github.com/Sangwon8799/SSD-GC-RL
- **보고서(PPT)**: [`docs/SSD-GC-RL_slides.pdf`](docs/SSD-GC-RL_slides.pdf) · 원본 [`docs/SSD-GC-RL_slides.pptx`](docs/SSD-GC-RL_slides.pptx)
- **학습된 모델**: [`models/`](models/) — https://github.com/Sangwon8799/SSD-GC-RL/tree/main/models
  (841판 · 판마다 검증 시드로 선택한 `best.pt` · `config.json` · 합 약 49.9 MB)
- **추가 실험(12월 3일)**: 실제 블록 트레이스 평가(E10 · UMass SPC Financial1 · Financial2) · 기록만으로의 학습(E11 · 행동 복제 · 오프라인 DQN · BCQ · CQL · IQL — 수업 11 · 12주차)

## 문제 정의

| 문제 | 상태 | 행동 | 보상 | 알고리즘 |
|---|---|---|---|---|
| 희생 블록 선택 — **최종 설계** | 장치 통계 7(닫힌 블록 유효 비율의 평균 · 흩어짐 · 거의 꽉 찬 블록의 몫 · GC 블록의 몫 · 직전 64번의 희생 u · WAF · 젊은 블록에 몰린 무효화의 몫) + 직전 β | 점수 (1 − u) × 나이^β ÷ u 의 β ∈ {0, 0.5, 1, 2} 선택 · **다음 GC 64번** 적용(β 0 = greedy · β 1 = cost-benefit) | −(64번 희생 블록 u 의 평균) | Double DQN · REINFORCE + 가치 기준선 · A2C · PPO(수업 6–9주차) |
| 희생 블록 선택 — 첫 설계(학습 실패 · 진단용 보존) | 후보 블록 8개 × 특징 8 + 장치 특징 4 | GC 마다 후보 8개 중 1개(greedy 순위 4 + cost-benefit 순위 4) | −(그 GC 의 희생 블록 u) | DQN · Double DQN · Dueling DQN · REINFORCE + 가치 기준선 |
| GC 수행 시점 | 빈 블록 수 · 유휴 경과 · 도착 간격 · 다음 희생 블록의 유효 비율 · 최근 포그라운드 GC | 대기 / 1블록 GC | −(요청 지연 합 + λ × 옮긴 블록 분량) | 표 Q-learning · DQN(시간 간격 할인) |

비교 기준: 규칙 5종(greedy · cost-benefit · FIFO · 무작위 · d-choices(8)) · 고정 β 4종 · 64번마다 무작위 β · 고정 번갈음(β 0 ↔ 1 · 0 ↔ 2) ·
「후보 중 무작위」(첫 설계) · 시점 규칙 (W, τ, W_e) 64개 · Bandit 5종(ε-greedy · UCB · Thompson · LinUCB · 할인율 0 의 DQN — 수업 5주차).

기록만으로의 학습(E11 · 최종 설계의 MDP · 환경 접근 없음): 규칙 정책 3종(무작위 β · 고정 번갈음 · 규칙 정책 7종 혼합)의 선택 기록 →
행동 복제(BC · 11주차) · 오프라인 DQN · BCQ · CQL · IQL(12주차) · 비교 기준 = 기록 정책 · 온라인 DQN.

## 설치

```bash
python3 -m venv venv && . venv/bin/activate          # Python 3.12
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

GPU 불필요(신경망 가중치 수천 개 · 규칙 선택 한 판 CPU 코어 1개로 1–2분).

## 실행

```bash
python -m tests.test_ftl                 # 손계산 검사 다섯(몇 초)
python -m tests.test_prep                # 트레이스 변환기 손계산 검사(MSR · SPC 형식)
python -m tests.test_offline             # 오프라인 학습기 검사(손실의 별도 계산과 대조 · BCQ 후보 · 기록 밖 행동 판정)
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

# 기록만으로의 학습(E11) — 기록 생성(약 1분) → 학습(약 30초 · 환경은 검증 · 시험 평가에만 사용)
python scripts/make_rule_dataset.py --exp-id ds-demo --policy rand --workload hc90-10 --seed 0           # → datasets/rand-hc90-10-s0.npz
python scripts/train_offline.py --exp-id demo-cql --algo cql --dataset datasets/rand-hc90-10-s0.npz --workload hc90-10 --seed 0 --reward-scale 10
#   --algo bc · odqn · cql · iql · bcq / --policy rand · alt · mix / 짧은 확인용: 기록 --decisions 64000 · 학습 --updates 300

# 실제 블록 트레이스 평가(E10) — 트레이스 내려받기(등록 불필요 · 약 27 MB) → 4 KiB 페이지 쓰기로 변환 → 평가(재학습 없음)
mkdir -p traces
curl -L -o traces/Financial1.spc.bz2 https://skulddata.cs.umass.edu/traces/storage/Financial1.spc.bz2
python scripts/prep_spc.py traces/Financial1.spc.bz2 traces/fin1.npy
python scripts/eval_trace.py --trace fin1=traces/fin1.npy --out results/trace-demo --only beta0,beta1,alt0-1,r2-dqn-hc90-10-s0    # 일부 정책만(약 2분)
```

## 전체 실험 재현

```bash
python scripts/experiments.py                                  # queues/rule.json · direct.json · timing.json · tune.json · offline_data.json · offline_tune.json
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

# E10 — 실제 블록 트레이스(모델 110개 × 창 6개 × 트레이스 4종 · 재학습 없음)
curl -L -o traces/Financial2.spc.bz2 https://skulddata.cs.umass.edu/traces/storage/Financial2.spc.bz2
python scripts/prep_spc.py traces/Financial1.spc.bz2 traces/fin1.npy --meta results/trace/trace_meta.json --name fin1
python scripts/prep_spc.py traces/Financial2.spc.bz2 traces/fin2.npy --meta results/trace/trace_meta.json --name fin2
python scripts/prep_spc.py traces/Financial1.spc.bz2 traces/fin1-v20.npy --asu 20 --meta results/trace/trace_meta.json --name fin1-v20
python scripts/prep_spc.py traces/Financial1.spc.bz2 traces/fin1-v4.npy --asu 4 --meta results/trace/trace_meta.json --name fin1-v4
python scripts/eval_trace.py --trace fin1=traces/fin1.npy --trace fin2=traces/fin2.npy --trace fin1-v20=traces/fin1-v20.npy --trace fin1-v4=traces/fin1-v4.npy

# E11 — 기록만으로의 학습(기록 87개 · 설정 탐색 96판 · 본 실험 375판)
python scripts/run_rule_baselines.py                           # 기록 정책의 기준 WAF(mix7 포함)
python scripts/run_queue.py --queue queues/offline_data.json --parallel 1    # 기록 생성(datasets/*.npz)
python scripts/run_queue.py --queue queues/offline_tune.json --parallel 2    # 보상 배율 탐색(튜닝 시드 10 · 11)
python scripts/pick_offline.py                                 # 검증 WAF 로 CQL · IQL 의 보상 배율 선택 → queues/offline.json
python scripts/run_queue.py --queue queues/offline.json --parallel 2         # BC · 오프라인 DQN · BCQ · CQL · IQL × 기록 3종

python scripts/plot_results.py                                 # results/figures/*.png · results/summary/*.csv
```

- 실행기: 완료 판 재실행 없음 · 중단 판은 체크포인트에서 재개.
- 시드: 학습 0–4 · 검증 9000+s · 9500+s(체크포인트 선택) · 시험 100–104(성적 전용 — 학습 · 선택에 미사용) · E8 · E11 설정 탐색 10 · 11.
- 트레이스(E10): 난수 시드 대신 겹치지 않는 창 6개 — 창 0 = 모델 선택 · 창 1–5 = 시험.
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

### E10 — 실제 블록 트레이스 평가(UMass SPC Financial1 · Financial2)

합성 워크로드로 학습한 에이전트(재학습 없음)의 공개 블록 트레이스 평가 — 트레이스 6등분 · 등분마다 앞 7U 쓰기 = 창 하나(채우기 → 3U 예열 → 4U 측정) · 창 0 = 알고리즘별 모델군(학습 워크로드) 선택 · 창 1–5 = 시험 · 에이전트 = 학습 시드 5개 평균 ± 95% 신뢰구간.

데이터(쓰기 요청만 사용 · 4 KiB 페이지 쓰기로 변환 · U = 장치의 논리 페이지 14,371개 · 발자국 = 한 번이라도 쓴 페이지 수 · 주소는 U 로 접음 · `results/trace/trace_meta.json` · `trace_stats.csv`):

| 트레이스 | 원본(볼륨) | 쓰기 요청 수 | 4 KiB 페이지 쓰기 수 | 발자국(페이지) | 창의 상위 20% 페이지 쓰기 몫 | 합성 워크로드 기준 위치 |
|---|---|---|---|---|---|---|
| fin1 | Financial1 · 전체 볼륨 | 4,099,354 | 7,384,396 | 946,451(65.9 U) | 0.55–0.61 | uniform – shift90-10 사이 |
| fin2 | Financial2 · 전체 볼륨 | 653,082 | 1,029,980 | 152,048(10.6 U) | 0.55–0.63 | shift90-10 – hc80-20 사이 |
| fin1-v20 | Financial1 · ASU 20 | 384,438 | 778,208 | 62,546(4.4 U) | 0.26–0.33 | uniform 이하 |
| fin1-v4 | Financial1 · ASU 4 | 235,836 | 622,326 | 36,666(2.6 U) | 0.89–0.94 | zipf1.0 – hc90-10 사이 |

WAF(시험 창 5개 평균):

| 트레이스 | 최선의 고정 규칙 | 무작위 β | 고정 번갈음 | DQN | REINFORCE | A2C | PPO |
|---|---|---|---|---|---|---|---|
| fin1 | β 1 = cost-benefit · 2.794 | 2.889 | 2.895 | 2.861 ± 0.084 | 2.786 ± 0.019 | 2.788 ± 0.087 | 2.814 ± 0.095 |
| fin2 | β 0.5 · 3.083 | 3.172 | 3.169 | 3.081 ± 0.010 | 3.105 ± 0.038 | 3.093 ± 0.011 | 3.084 ± 0.006 |
| fin1-v20 | β 0 = greedy · 2.226 | 2.661 | 2.429 | 2.476 ± 0.102 | 2.247 ± 0.025 | 2.236 ± 0.018 | 2.586 ± 0.156 |
| fin1-v4 | β 0.5 · 1.365 | 1.481 | 1.344 | 1.363 ± 0.022 | 1.358 ± 0.016 | 1.343 ± 0.018 | 1.354 ± 0.005 |

최선의 고정 규칙 대비 WAF 차이(같은 창 짝 · 평균 ± 95% 신뢰구간(창 5개) · 양수 = 고정 규칙보다 높은 WAF · 괄호 = 창 0 으로 고른 학습 워크로드):

| 트레이스 | 고정 번갈음 | DQN | REINFORCE | A2C | PPO |
|---|---|---|---|---|---|
| fin1 | +3.6 ± 2.8% | +2.4 ± 1.2%(hc90-10) | −0.3 ± 1.3%(zipf1.0) | −0.2 ± 1.3%(hc90-10) | +0.7 ± 1.0%(hc90-10) |
| fin2 | +2.8 ± 1.5% | −0.1 ± 1.0%(zipf1.0) | +0.7 ± 0.8%(zipf1.0) | +0.3 ± 0.9%(zipf1.0) | +0.0 ± 0.9%(zipf1.0) |
| fin1-v20 | +9.2 ± 3.3% | +11.3 ± 2.6%(hc90-10) | +1.0 ± 1.2%(uniform) | +0.5 ± 0.5%(uniform) | +16.3 ± 3.5%(hc90-10) |
| fin1-v4 | −1.5 ± 2.1% | −0.1 ± 1.5%(shift90-10) | −0.5 ± 1.7%(zipf1.0) | −1.5 ± 2.6%(zipf1.0) | −0.8 ± 2.2%(hc80-20) |

- 16칸(트레이스 4 × 알고리즘 4): 최선의 고정 규칙 대비 유의한 감소 0칸 · 차이 없음 13칸 · 유의한 증가 3칸(fin1 DQN · fin1-v20 DQN · fin1-v20 PPO) · 차이 범위 −1.5 ~ +16.3% — 합성 워크로드의 이득(3.8–8.1%)의 미전이.
- 최선의 고정 규칙: fin1 β 1 · fin2 β 0.5 · fin1-v20 β 0 · fin1-v4 β 0.5 — 트레이스마다 다른 규칙 · 창 1–5 기준 사후 최선(에이전트에 불리한 기준) · 창 0 기준 선택과의 일치 3 / 4.
- 고정 번갈음(β 0 ↔ 1 · 0 ↔ 2 중 우수한 쪽): 4종 중 최선의 고정 규칙보다 유의하게 높은 WAF 3종 · 차이 없음 1종 · 유의하게 낮은 WAF 0종.
- 사후 최선의 학습 워크로드 기준(선택에 시험 창 사용 — 참고): 유의한 감소 2칸 · 차이 없음 13칸 · 유의한 증가 1칸 · 학습 워크로드별 전체 표 `results/summary/e10_trace_transfer.csv`.
- 쓰기 쏠림(창 7U 의 상위 20% 페이지 쓰기 몫): 합성 uniform 0.31 · shift90-10 0.60 · hc80-20 0.80 · zipf1.0 0.86 · hc90-10 0.93 / 트레이스 fin1 0.55–0.61 · fin2 0.55–0.63 · fin1-v20 0.26–0.33 · fin1-v4 0.89–0.94(`results/trace/trace_stats.csv`).
- 원자료: `results/trace/eval_<트레이스>.csv`(정책 × 창) · 요약 `results/summary/e10_trace_waf.csv` · `e10_trace_chosen.json`.

### E11 — 기록만으로의 학습: 모방 학습(11주차) · 오프라인 강화학습(12주차)

E2 와 같은 MDP — 환경 접근 없이 규칙 정책의 선택 기록(전이 6,250개 = 온라인 학습 1판의 예산 GC 40만 번)만으로 학습 · 학습기 5종 × 기록 3종 × 워크로드 5종 × 학습 시드 5개 = 375판 · 평가 = E2 와 같은 시험 시드 · 보고 수치 = 마지막 갱신 뒤의 정책(`model.pt` · 환경 평가에 의한 체크포인트 선택 없음).

기록 3종(워크로드 5종 × 시드 5개 평균 · `results/offline/datasets.csv` · `results/summary/e11_datasets.csv`):

| 기록 | 기록 정책 | β 0 · 0.5 · 1 · 2 선택 비율(%) | 전환 비율 | 등장한 (직전 규칙, 선택) 쌍 | 기록 정책의 WAF(5종 평균) |
|---|---|---|---|---|---|
| rand | 무작위 β | 25 · 25 · 25 · 25 | 0.75 | 16.0 / 16 | 3.433 |
| alt | 고정 번갈음(β 0 ↔ 1) | 50 · 0 · 50 · 0 | 1.00 | 2.0 / 16 | 3.381 |
| mix | 규칙 정책 7종 혼합 | 33 · 18 · 25 · 24 | 0.40 | 16.0 / 16 | 3.498 |

학습기 5종(`ssdgc/agents/rule_offline.py` · PyTorch 직접 구현):

| 학습기(수업) | 목적 함수 | 기록에 없는 행동의 처리 |
|---|---|---|
| BC — 행동 복제(11주차) | max E_D(log π(a\|s)) · 보상 미사용 | 기록의 행동 분포만 모방 |
| 오프라인 DQN(12주차 · 보정 없는 기준) | y = r + γ max_a′ Q′(s′, a′) · 얼린 기록에서의 DQN | 처리 없음 — 기록에 없는 행동의 Q 를 목표값에 사용(외삽 오차) |
| BCQ(12주차) | y = r + γ max_a′ (λ min_j Q′_j + (1 − λ) max_j Q′_j) · a′ 는 후보(s′) 안 · Q 2개 | 생성 모델 G(a\|s) 의 확률 비 > 0.3 인 행동만 후보 |
| CQL(12주차) | L = L_DQN + α E_D(log Σ_a′ exp Q(s, a′) − Q(s, a)) · α = 1 | 기록에 없는 행동의 Q 에 벌점 — 보수적 가치 |
| IQL(12주차) | V: 기대분위 회귀(τ = 0.7) · Q: (r + γ V(s′) − Q(s, a))² · 정책: exp(β(Q′ − V)) 가중 행동 복제 | 행동에 대한 max 미사용 — 기록의 행동만으로 가치 학습 |

- 공통 설정: 신경망 11 → 64 → 64 · 배치 256 · Adam 0.0003 · 목표 신경망 지연 갱신 0.005 · 갱신 3,125회 · γ 0.9 · CQL α 1 · IQL τ 0.7 · β 3 · BCQ 문턱 0.3 · λ 0.75 · 보상 r′ = (r − 기록 평균) × 배율.
- 보상 배율 탐색(튜닝 시드 10 · 11 · 워크로드 2종 · 기록 3종 · 마지막 정책의 검증 WAF ÷ 배율 1 의 값 · `scripts/pick_offline.py` · `results/summary/e11_tuning.csv`) — 선택: CQL · IQL 모두 10 · 오프라인 DQN · BCQ = CQL 의 값:

| 학습기 | 보상 배율 1 | 10 | 100 | 1,000 | 선택 |
|---|---|---|---|---|---|
| CQL | 1.000 | 0.922 | 0.930 | 1.067 | 10 |
| IQL | 1.000 | 0.940 | 0.960 | 0.984 | 10 |

온라인 DQN(E2 · 검증 선택 체크포인트) 대비 WAF 차이 — 워크로드 5종 평균(괄호 = 5종의 최소 ~ 최대) · 「1% 이내」 = 온라인 DQN 의 평균 WAF + 1% 이내인 워크로드 수:

| 학습기 | rand — 온라인 DQN 대비 | 1% 이내 | alt — 온라인 DQN 대비 | 1% 이내 | mix — 온라인 DQN 대비 | 1% 이내 |
|---|---|---|---|---|---|---|
| 기록 정책(학습 없음) | +2.8%(+0.9 ~ +5.1) | 1 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +5.1%(+1.3 ~ +8.2) | 0 / 5 |
| BC | +10.8%(+1.1 ~ +25.9) | 0 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +27.5%(+1.2 ~ +72.9) | 0 / 5 |
| 오프라인 DQN | +0.6%(+0.1 ~ +1.0) | 5 / 5 | +31.3%(+0.8 ~ +73.0) | 1 / 5 | +0.5%(+0.1 ~ +1.1) | 4 / 5 |
| BCQ | +0.7%(+0.0 ~ +1.0) | 5 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +20.4%(+0.2 ~ +55.8) | 1 / 5 |
| CQL | +1.4%(+0.4 ~ +2.4) | 2 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +9.0%(+1.2 ~ +17.6) | 0 / 5 |
| IQL | +1.5%(+0.5 ~ +3.4) | 2 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +3.6%(+1.2 ~ +7.3) | 0 / 5 |

rand 기록(무작위 β) — WAF(학습 시드 5개 평균 ± 95% 신뢰구간 · 기록 정책 = 시험 시드 5개 평균):

| 워크로드 | 기록 정책 | BC | 오프라인 DQN | BCQ | CQL | IQL | 온라인 DQN |
|---|---|---|---|---|---|---|---|
| uniform | 4.341 | 4.349 ± 0.045 | 4.307 ± 0.005 | 4.303 ± 0.006 | 4.319 ± 0.028 | 4.324 ± 0.024 | 4.302 ± 0.003 |
| hc80-20 | 3.862 | 4.000 ± 0.327 | 3.819 ± 0.005 | 3.819 ± 0.008 | 3.870 ± 0.068 | 3.845 ± 0.062 | 3.786 ± 0.029 |
| hc90-10 | 2.698 | 2.869 ± 0.308 | 2.649 ± 0.010 | 2.648 ± 0.012 | 2.650 ± 0.012 | 2.655 ± 0.016 | 2.629 ± 0.009 |
| zipf1.0 | 3.378 | 3.611 ± 0.539 | 3.246 ± 0.074 | 3.246 ± 0.065 | 3.291 ± 0.099 | 3.325 ± 0.072 | 3.215 ± 0.015 |
| shift90-10 | 2.885 | 3.504 ± 0.755 | 2.795 ± 0.034 | 2.803 ± 0.027 | 2.814 ± 0.018 | 2.818 ± 0.018 | 2.784 ± 0.025 |

alt 기록(고정 번갈음(β 0 ↔ 1)) — WAF(학습 시드 5개 평균 ± 95% 신뢰구간 · 기록 정책 = 시험 시드 5개 평균):

| 워크로드 | 기록 정책 | BC | 오프라인 DQN | BCQ | CQL | IQL | 온라인 DQN |
|---|---|---|---|---|---|---|---|
| uniform | 4.325 | 4.325 ± 0.000 | 4.337 ± 0.048 | 4.325 ± 0.000 | 4.325 ± 0.000 | 4.325 ± 0.000 | 4.302 ± 0.003 |
| hc80-20 | 3.781 | 3.781 ± 0.000 | 4.445 ± 0.000 | 3.781 ± 0.000 | 3.781 ± 0.000 | 3.781 ± 0.000 | 3.786 ± 0.029 |
| hc90-10 | 2.630 | 2.630 ± 0.000 | 4.547 ± 0.000 | 2.630 ± 0.000 | 2.630 ± 0.000 | 2.630 ± 0.000 | 2.629 ± 0.009 |
| zipf1.0 | 3.343 | 3.343 ± 0.000 | 4.328 ± 0.000 | 3.343 ± 0.000 | 3.343 ± 0.000 | 3.343 ± 0.000 | 3.215 ± 0.015 |
| shift90-10 | 2.829 | 2.829 ± 0.000 | 3.637 ± 0.802 | 2.829 ± 0.000 | 2.829 ± 0.000 | 2.829 ± 0.000 | 2.784 ± 0.025 |

mix 기록(규칙 정책 7종 혼합) — WAF(학습 시드 5개 평균 ± 95% 신뢰구간 · 기록 정책 = 시험 시드 5개 평균):

| 워크로드 | 기록 정책 | BC | 오프라인 DQN | BCQ | CQL | IQL | 온라인 DQN |
|---|---|---|---|---|---|---|---|
| uniform | 4.360 | 4.353 ± 0.000 | 4.306 ± 0.005 | 4.309 ± 0.000 | 4.353 ± 0.000 | 4.353 ± 0.000 | 4.302 ± 0.003 |
| hc80-20 | 3.881 | 4.445 ± 0.000 | 3.810 ± 0.041 | 4.444 ± 0.003 | 4.305 ± 0.388 | 3.845 ± 0.125 | 3.786 ± 0.029 |
| hc90-10 | 2.795 | 4.547 ± 0.001 | 2.637 ± 0.027 | 4.096 ± 1.010 | 3.093 ± 1.015 | 2.728 ± 0.152 | 2.629 ± 0.009 |
| zipf1.0 | 3.479 | 3.371 ± 0.015 | 3.220 ± 0.008 | 3.413 ± 0.129 | 3.351 ± 0.016 | 3.359 ± 0.025 | 3.215 ± 0.015 |
| shift90-10 | 2.977 | 3.924 ± 1.003 | 2.815 ± 0.011 | 3.409 ± 0.932 | 3.016 ± 0.011 | 2.986 ± 0.048 | 2.784 ± 0.025 |

- 무작위 기록(16쌍 고르게 등장): 오프라인 강화학습 4종 = 기록 정책 대비 −2.1 ~ −1.3% · 온라인 DQN 의 +1% 이내 20칸 중 14칸.
- 번갈음 기록(2쌍만 등장): BC · BCQ · CQL · IQL = 기록 정책과 같은 WAF(+0.0%) · 오프라인 DQN = 기록 정책 대비 +29.8%(다음 쪽).
- 혼합 기록: 오프라인 DQN · IQL = 기록 정책 대비 −4.3% · −1.3% / BCQ · CQL = +14.5% · +3.8% — 규칙 하나로 굳은 마지막 정책(쓰기 집중 4종 20판 중): BC 13 · 오프라인 DQN 0 · BCQ 9 · CQL 11 · IQL 5.
- 행동 복제(굳힌 정책): 쓰기 집중 4종 20판 중 무작위 기록 10판 · 혼합 기록 13판이 규칙 하나로 고착 — 기록 정책 대비 +7.7% · +21.2%.
- 온라인 DQN 의 +1% 이내 워크로드 수(5종 중) — 무작위 기록: BC 0 · 오프라인 DQN 5 · BCQ 5 · CQL 2 · IQL 2 · 번갈음 기록: BC 3 · 오프라인 DQN 1 · BCQ 3 · CQL 3 · IQL 3 · 혼합 기록: BC 0 · 오프라인 DQN 4 · BCQ 1 · CQL 0 · IQL 0.
- 혼합 기록에서 드문 행동(그 직전 규칙 뒤 선택 비율 5% 미만)을 고른 상태의 비율: 오프라인 DQN 51% · BCQ 1% · CQL 0% · IQL 5% — 기록 정책의 다수 행동(같은 규칙의 반복)에 묶이는 정도의 차이.

마지막 정책이 규칙 하나만 고르는 판 수(쓰기 집중 워크로드 4종 × 시드 5개 = 20판 중 — uniform 은 규칙 하나(β 0)가 최선이라 제외):

| 학습기 | rand 기록 | alt 기록 | mix 기록 |
|---|---|---|---|
| BC | 10 / 20 | 0 / 20 | 13 / 20 |
| 오프라인 DQN | 1 / 20 | 16 / 20 | 0 / 20 |
| BCQ | 0 / 20 | 0 / 20 | 9 / 20 |
| CQL | 4 / 20 | 0 / 20 | 11 / 20 |
| IQL | 5 / 20 | 0 / 20 | 5 / 20 |

검증 시드로 고른 체크포인트(`best.pt` · 온라인 에이전트와 같은 선택 방식 · 환경 평가 사용 — 참고) 기준의 같은 표:

| 학습기 | rand — 온라인 DQN 대비 | 1% 이내 | alt — 온라인 DQN 대비 | 1% 이내 | mix — 온라인 DQN 대비 | 1% 이내 |
|---|---|---|---|---|---|---|
| 기록 정책(학습 없음) | +2.8%(+0.9 ~ +5.1) | 1 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +5.1%(+1.3 ~ +8.2) | 0 / 5 |
| BC | +9.3%(+0.9 ~ +21.4) | 1 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +25.4%(+1.2 ~ +67.8) | 0 / 5 |
| 오프라인 DQN | +0.4%(+0.1 ~ +0.9) | 5 / 5 | +30.8%(+0.3 ~ +73.0) | 1 / 5 | +0.1%(−0.3 ~ +0.7) | 5 / 5 |
| BCQ | +0.5%(+0.1 ~ +1.1) | 4 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +7.6%(+0.1 ~ +17.6) | 2 / 5 |
| CQL | +0.6%(−0.2 ~ +1.5) | 4 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +5.2%(+1.2 ~ +8.0) | 0 / 5 |
| IQL | +1.5%(+0.0 ~ +3.4) | 2 / 5 | +1.2%(−0.1 ~ +4.0) | 3 / 5 | +2.0%(+0.8 ~ +4.0) | 1 / 5 |


외삽 오차 — 번갈음 기록(상황마다 행동 1종)에서의 진단(워크로드 5종 × 시드 5개 평균 · 「기록 밖」 = 그 직전 규칙 뒤에 기록이 한 번도 고르지 않은 행동 · Q 의 단위 = 기록 평균을 뺀 보상의 할인 합 · `results/summary/e11_extrapolation.csv`):

| 학습기 | 기록 밖 행동 선택 비율 | Q 평균(기록 안) | Q 평균(기록 밖) | 약속 대비 실제 WAF 차이 | 규칙 하나로 굳은 판(쓰기 집중 4종) | 기록 정책 대비 WAF |
|---|---|---|---|---|---|---|
| BC | 0.0% | — | — | — | 0 / 20 | +0.0%(+0.0 ~ +0.0) |
| 오프라인 DQN | 50.3% | +0.224 | +0.064 | +25.5% | 16 / 20 | +29.8%(+0.3 ~ +72.9) |
| BCQ | 0.0% | −0.001 | +0.001 | +0.4% | 0 / 20 | +0.0%(+0.0 ~ +0.0) |
| CQL | 0.0% | +0.006 | −0.983 | +0.7% | 0 / 20 | +0.0%(+0.0 ~ +0.0) |
| IQL | 0.0% | +0.004 | −0.003 | +0.6% | 0 / 20 | +0.0%(+0.0 ~ +0.0) |

약속 대비 실제 WAF 차이(양수 = 낙관 — 실제 WAF 가 학습기의 Q 가 약속한 값보다 높음 · 약속한 WAF = 1 ÷ (1 + 기록 평균 보상 + (1 − γ) × 평균 Q(s, 정책의 행동))):

| 학습기 | rand 기록 | alt 기록 | mix 기록 |
|---|---|---|---|
| 오프라인 DQN | +1.2% | +25.5% | −0.6% |
| BCQ | +1.1% | +0.4% | +8.2% |
| CQL | +1.0% | +0.7% | +4.2% |
| IQL | −0.1% | +0.6% | −0.7% |

- 번갈음 기록: (직전 규칙, 선택) 16쌍 중 2쌍만 등장 — 나머지 쌍의 Q 는 근거 없는 추정값.
- 오프라인 DQN(보정 없음): 기록 밖 행동의 Q 평균 +0.064(기록 안 +0.224) · 기록 밖 행동 선택 50% · 기록 정책 대비 WAF +29.8%(+0.3 ~ +72.9).
- CQL: 기록 밖 행동의 Q 평균 −0.983(벌점) · BCQ: 후보 제한 · IQL: max 미사용 — 3종 모두 기록 밖 선택 0% · 기록 정책과 같은 WAF.
- 덮음이 넓은 기록에서는 반대: 오프라인 DQN = 기록 정책 대비 무작위 기록 −2.1% · 혼합 기록 −4.3% — 혼합 기록의 BCQ · CQL = +14.5% · +3.8%.
- 원자료: `models/r11-*/done.json`(판마다 `final_waf` · `best_waf` · `offline` 진단) · 요약 `results/summary/e11_offline_final_waf.csv` · `e11_offline_best_waf.csv` · `e11_extrapolation.csv` · `e11_datasets.csv` · 그래프 `results/figures/e11_*.png`.

### 학습 시간

학습 판 846개 + 시범 35개 · CPU 코어 1개 기준 합 약 16.5시간 · 규칙 선택 한 판 1–3분 · 시점 한 판 4–12분 · GPU 없음.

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
| 11 | 모방 학습 · 행동 복제 · 분포 이동 · DAgger | 기록된 규칙 선택(펌웨어의 GC 로그에 해당)의 행동 복제(BC) — 기록 정책의 재현 여부(E11) | `ssdgc/agents/rule_offline.py` |
| 12 | 오프라인 강화학습 · 외삽 오차 · BCQ · CQL · IQL | 기록 3종에서의 DQN(얼린 기록) · BCQ · CQL · IQL — 기록 정책 · 온라인 DQN 과의 비교 · 외삽 오차의 측정(E11) | `ssdgc/agents/rule_offline.py` · `scripts/train_offline.py` |
| 13–15 | 역강화학습 · RLHF · RLVR | 미적용 — 보상이 식(WAF)으로 주어져 보상을 배울 필요가 없는 문제 | — |

## 학습된 모델

링크: https://github.com/Sangwon8799/SSD-GC-RL/tree/main/models

- 내용: 판마다 검증 시드로 선택한 체크포인트(`best.pt`) · 설정(`config.json`) · 평가 기록(`done.json` · `eval_log.csv`) — 841판 · 파일 3709개 · 합 약 49.9 MB.
- E11(`r11-*`): `model.pt` = 마지막 갱신 뒤의 정책(환경 평가에 의한 선택 없음 — 보고한 주 수치) · `best.pt` = 검증 시드로 선택한 체크포인트.
- 수령: `git clone` 또는 GitHub **Code → Download ZIP**(저장소와 함께).
- 판 이름: `<실험>-<알고리즘>-<워크로드 또는 설정>-s<학습 시드>`(예: `r2-dqn-hc90-10-s0` = E2 · Double DQN · hc90-10 · 학습 시드 0 · `r3-dqn-gamma0.5-pool-s1` = E3 · 할인율 0.5 · 5종 혼합 학습 · 시드 1 · `r8-ppo-zipf1.0-s2` = E8 · PPO · `r8t-ppo-K3-hc90-10-s10` = E8 설정 탐색 · `r9-ucb-hc80-20-s0` = E9 · UCB Bandit · `r11-cql-rand-hc90-10-s0` = E11 · CQL · 무작위 β 기록 · `r11t-iql-c10-mix-zipf1.0-s10` = E11 설정 탐색).
- 불러오기(저장소 최상위):

```python
import json, torch, sys
sys.path.insert(0, "scripts")
from train_rule import build                      # 첫 설계의 판은 train.build_agent
from ssdgc.rule_env import RuleAgentPolicy
from ssdgc.env import run_policy
run = "models/r2-dqn-hc90-10-s0"                  # 다른 판도 같은 꼴(r2 · r3 · r4 · r7 · r8 · r9 · r11 = 최종 설계)
cfg = json.load(open(f"{run}/config.json"))
agent = build(cfg)
agent.load_state_dict(torch.load(f"{run}/best.pt", weights_only=False))
pol = RuleAgentPolicy(agent, cfg["M"], stochastic=bool(cfg["eval_stochastic"]), acts=cfg["acts"], drop=cfg["drop"])
print(run_policy(pol, "hc90-10", seed=100)["waf"])
```

## 데이터 출처

- 합성 워크로드 5종(uniform · hc80-20 · hc90-10 · zipf1.0 · shift90-10): 코드의 난수 시드 기반 생성 · 외부 데이터 미사용.
- 공개 블록 트레이스(E10 · 평가 전용): UMass Trace Repository 의 SPC 트레이스 `Financial1` · `Financial2`(금융 기관 2곳의 OLTP 응용 블록 I/O — HP · IBM · Storage Performance Council 제공) ·
  https://traces.cs.umass.edu/docs/traces/storage/ · 내려받기 주소 https://skulddata.cs.umass.edu/traces/storage/Financial1.spc.bz2 · Financial2.spc.bz2 · 개인 정보 등록 불필요 ·
  라이선스: 저장소 고지 「별도 표기가 없는 자료는 CC BY 4.0」 · 형식 SPC Trace File Format Specification 1.0.1(ASU, LBA, Size, Opcode, Timestamp) · **트레이스 원본 · 변환본 미수록**(`traces/` 는 `.gitignore`) ·
  사용 범위: 쓰기 요청 전체(Financial1 4,099,354건 · Financial2 653,082건) + Financial1 의 ASU 20 · ASU 4 · 변환 `scripts/prep_spc.py`(위 명령).
- MSR Cambridge 트레이스(SNIA IOTTA 저장소): 내려받기의 개인 정보 등록 요구로 미사용 · 입력 경로(`scripts/prep_msr.py`)만 코드에 유지.
- 기록 데이터(E11): 규칙 정책의 선택 기록 — 코드로 생성(`scripts/make_rule_dataset.py`) · 외부 데이터 미사용 · 기록 파일 미수록(`datasets/` 는 `.gitignore` · 기록별 통계 `results/offline/datasets.csv`).
- 시뮬레이터 검증의 발표된 수치: Xiang · Kurkoski, 「An Improved Analytical Expression for Write Amplification in NAND Flash」(arXiv:1110.4245)의 greedy 시뮬레이션 값.

## 생성형 AI 활용 범위

- AI(Claude) 수행: 명세서 해석 · 문제 설계 · 실험 계획 · 시뮬레이터 · 환경 · 에이전트 · 실험 실행 · 그래프 · 보고서(PPT) 초안.
- 강화학습 부분(재현 버퍼 · DQN 손실 · REINFORCE · A2C · PPO · Bandit · 표 Q-learning · 행동 복제 · 오프라인 DQN · BCQ · CQL · IQL): PyTorch 텐서 · NumPy 배열 연산으로 직접 구현 · Stable-Baselines · d3rlpy 등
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
| 최종 설계 — 학습 · 평가 | `scripts/train_rule.py:128` | 검증 시드 기반 best.pt 선택 · 시험 시드 100–104 측정 · REINFORCE 의 평가 방식 |
| A2C — n-단계 리턴 · 갱신 | `ssdgc/agents/rule_ac.py:72` | 끝 상태 가치로 부트스트랩한 n-단계 리턴 · 어드밴티지 detach · 행위자 · 비평자 개별 갱신 |
| PPO — GAE · 잘린 목적 | `ssdgc/agents/rule_ac.py:111` | 옛 정책의 로그 확률 · 가치의 갱신 전 1회 계산 · GAE 점화식 · 잘린 목적의 두 항 최솟값 · K 에포크 |
| Bandit — ε-greedy · UCB · Thompson | `ssdgc/agents/rule_bandits.py:52` | 표본 평균 Q · UCB 보너스 √(2 ln t ÷ N) · Beta 갱신 · 평가 시 탐험 없는 최대 팔 |
| Bandit — LinUCB | `ssdgc/agents/rule_bandits.py:104` | 팔마다 릿지 회귀 · 신뢰 폭 · Sherman–Morrison 갱신 |
| E8 설정 고르기 | `scripts/pick_tuned.py:32` | 검증 WAF(best_val)만 사용 · 튜닝 시드(10 · 11)와 본 실험 시드(0–4)의 분리 |
| 트레이스 변환(SPC) | `scripts/prep_spc.py:29` | 쓰기 요청만 유지 · 512바이트 섹터 → 4 KiB 페이지 · (볼륨, 페이지)의 첫 등장 순 재번호 |
| 트레이스 평가 창 | `scripts/eval_trace.py:61` | 토막마다 앞 7U 쓰기 = 창 · 창 0 = 모델 선택 전용 · 창 1–5 = 시험 |
| 기록 만들기(E11) | `scripts/make_rule_dataset.py:33` | 학습 없는 규칙 정책의 선택 기록 · 전이 (s, a, r, s′) 의 원형 저장 |
| 모방 · 오프라인 — BC · DQN · CQL | `ssdgc/agents/rule_offline.py:126` | BC 의 보상 미사용 · DQN 목표 = 전체 행동의 max · CQL 벌점 = log-sum-exp − 기록 행동의 Q |
| 오프라인 — IQL | `ssdgc/agents/rule_offline.py:169` | 행동에 대한 max 부재 · 기대분위 손실 · 가중치 exp(β(Q′ − V)) 의 상한 |
| 오프라인 — BCQ | `ssdgc/agents/rule_offline.py:211` | 생성 모델의 확률 비 기반 후보 · 후보 안에서만의 max · Q 2개의 혼합 |
| 오프라인 학습 · 진단 | `scripts/train_offline.py:52` | 학습 중 환경 미호출(검증 · 시험 평가뿐) · 기록 밖 행동의 판정 · 마지막 정책과 선택 체크포인트의 개별 기록 |
| E11 설정 고르기 | `scripts/pick_offline.py:39` | 튜닝 시드의 검증 WAF(마지막 정책)만 사용 · 시험 시드 미사용 |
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
ssdgc/agents/     규칙 고르기(rule_agents.py — DQN · REINFORCE · rule_ac.py — A2C · PPO · rule_bandits.py — Bandit · rule_offline.py — BC · 오프라인 DQN · BCQ · CQL · IQL) · 첫 설계 DQN 계열(dqn.py) · REINFORCE(reinforce.py) · 시점 에이전트(timing_agents.py)
scripts/          검증 · 기준 · 학습 · 실험 대기열 · 평가 · 그래프
tests/            손계산 검사
results/          검증 · 기준 · 요약 CSV · 그래프 · 트레이스 평가(trace/) · 기록 통계(offline/)
models/           학습된 모델(best.pt · config.json · E11 은 model.pt 포함)
```
