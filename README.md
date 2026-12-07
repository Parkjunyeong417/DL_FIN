# 기울기 누적으로 32장 배치의 가중치 갱신 재현하기

scikit-learn 손글씨 숫자 데이터와 PyTorch를 사용해 32장 기준 배치(A), 8장 작은 배치(B), 8장 기울기 누적(C)을 비교합니다. 같은 코드로 4장 조건도 시연할 수 있습니다.

## 설치와 실행

Python 3.12와 CPU에서 실행합니다. Anaconda를 사용하는 Windows에서는 Anaconda PowerShell Prompt에서 아래 명령을 실행합니다. 저장소 폴더에서 실행하면 JupyterLab에 노트북이 바로 표시됩니다.

```powershell
conda create -n dl-final python=3.12 -y
conda activate dl-final
python -m pip install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "scikit-learn==1.8.0" "numpy==2.3.5" jupyterlab
python -m jupyterlab
```

이미 Python 3.12 환경을 쓰고 있다면 패키지 설치 명령부터 실행해도 됩니다. 데이터는 scikit-learn에 포함되어 있습니다.

## 셀 실행 순서

1. `gradient_accumulation.ipynb`를 열고 첫 Markdown 셀의 실행 전 예측을 작성합니다.
2. 데이터 준비, 모델과 갱신 규칙, A·B·C 학습과 테스트를 순서대로 실행합니다.
3. 결과표에서 첫 32장 후 A 대비 최대 가중치 차이, 5에포크 총 갱신 횟수, 테스트 정답 수와 정확도를 확인합니다.
4. 4장 실험에서는 마지막 셀의 `demo_micro_batch_size = 8`을 `demo_micro_batch_size = 4`로 바꾸고 마지막 셀을 실행합니다. 첫 32장에 대한 가중치 갱신 횟수와 A 대비 최대 가중치 차이가 출력됩니다. 이 셀은 실행할 때마다 같은 초기 가중치에서 시작합니다.

촬영할 때는 첫 32장만 재실행하기 전에 누적 횟수와 평균 손실을 어떻게 조정할지 설명합니다. 기준 A의 가중치를 참조하므로 커널을 다시 시작했다면 위의 학습 셀까지 먼저 실행합니다.

## 비교 조건

- `load_digits()`의 8×8 이미지를 16으로 나누어 길이 64로 변환합니다. `train_size=1280`, `stratify=y`, `random_state=42`로 분할합니다.
- `Linear(64, 32) → ReLU → Linear(32, 10)` 모델과 평균 교차 엔트로피를 사용합니다. SGD의 학습률은 0.1, 모멘텀은 0입니다.
- 같은 초기 가중치와 고정된 학습 순서로 각각 5에포크를 실행합니다. A, B, C의 총 갱신 횟수는 각각 200회, 800회, 200회입니다. 가중치 차이의 마지막 자릿수는 실행 환경의 부동소수점 연산에 따라 달라질 수 있습니다.


## 코드에서 갱신 횟수 확인

`new_model_and_optimizer()`에서 등록한 콜백이 `optimizer.step()` 완료 직후마다 횟수를 1씩 올립니다. 기본 실험은 첫 32장 후와 5에포크 후의 실제 호출 횟수를 함께 출력합니다. `train_group()`을 펼쳐 보면 `zero_grad()`로 갱신을 시작하고 각 묶음에 `backward()`를 적용한 뒤 반복문 밖에서 `step()`을 한 번 실행하는 흐름을 볼 수 있습니다.
