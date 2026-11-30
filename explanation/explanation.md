# A Neural Network From Scratch, With Proof of Correctness

> [!abstract] Summary
> I built a 2-hidden-layer network (784-256-128-10) in pure NumPy and trained it on MNIST. I derived the backprop gradients by hand and verified them with a centered finite-difference check (**max relative error 6.4e-8**). I compared SGD with Adam, ran five experiments, and reached **98.21% test accuracy**. I then analysed the errors with a confusion matrix.

---

## 1. Approach

- **Data:** MNIST, pixels scaled to $[0,1]$. The 60,000 training images were split into 50,000 train and 10,000 validation. The 10,000 test images were used **once**, after the model was chosen on validation accuracy.
- **Code structure:** small functions for `init_params` (zeros, Xavier, He), `forward`, `softmax_cross_entropy`, `backward`, `grad_check`, `sgd_step`, an `Adam` class, and a mini-batch `train` loop.
- **Experiments:** each is a `Config` dataclass with exactly one field changed from the base, so every comparison isolates one variable.
- **Precision:** weights are float64, because finite differences lose accuracy in float32.
- **Layout:** data is row-major, with $X\in\mathbb{R}^{N\times784}$, $W_i\in\mathbb{R}^{m\times n}$ and $b_i\in\mathbb{R}^{n}$. The forward pass is `X @ W + b`.

---

## 2. The Mathematics

For one sample, $z\in\mathbb{R}^K$ are the logits, $y$ is the true class, $p=\mathrm{softmax}(z)$, and $L=-\log p_y$.

### 2.1 Softmax Jacobian

With $p_i = e^{z_i}/S$ and $S=\sum_j e^{z_j}$, so that $\partial S/\partial z_j = e^{z_j}$, the quotient rule gives:

$$\frac{\partial p_i}{\partial z_i}=\frac{e^{z_i}S-e^{2z_i}}{S^2}=p_i(1-p_i),\qquad \frac{\partial p_i}{\partial z_j}=-p_ip_j\quad(i\ne j)$$

Combined: $\dfrac{\partial p_i}{\partial z_j}=p_i(\delta_{ij}-p_j)$.

### 2.2 Cross-entropy gradient

$$\frac{\partial L}{\partial z_k}=-\frac{1}{p_y}\frac{\partial p_y}{\partial z_k} =\begin{cases}p_y-1 & k=y\ p_k & k\neq y\end{cases} \quad\Longrightarrow\quad \frac{\partial L}{\partial z}=p-e_y$$

> [!check] Cross-check Write $L=-z_y+\log\sum_j e^{z_j}$. Then $\partial L/\partial z_k=-\delta_{ky}+p_k$, which is the same result.

For a batch of $N$ the loss is the mean, so

$$\frac{\partial L}{\partial z_{n,k}}=\frac{p_{n,k}-\mathbf{1}[k=y_n]}{N}$$

Each row sums to zero (observed $\sim10^{-17}$), which serves as a sanity check.

> [!tip] Numerical stability Softmax is unchanged if you subtract $c=\max_j z_j$ from all logits, and this prevents overflow. Computing in log space, $\log p_i=(z_i-c)-\log\sum_j e^{z_j-c}$, avoids $\log 0$.

### 2.3 ReLU backward

$a=\max(0,z)$ is applied elementwise, so its Jacobian is diagonal with entries $\mathbf 1[z_i>0]$. The value at the kink $z=0$ is set to 0 by convention.

$$dz = da\odot\mathbf 1[z>0]$$

### 2.4 Linear layer backward

For $Z=AW+b$ with upstream gradient $G=\partial L/\partial Z$:

$$dW=A^\top G,\qquad db=\sum_n G_{n,:},\qquad dA=GW^\top$$

The bias gradient sums over the batch because the bias was broadcast across rows in the forward pass.

### 2.5 Full backward pass

1. $dz_3=(p-\text{onehot})/N$
2. $dW_3=a_2^\top dz_3,\quad db_3=\sum dz_3,\quad da_2=dz_3W_3^\top$
3. $dz_2=da_2\odot\mathbf 1[z_2>0]$
4. $dW_2=a_1^\top dz_2,\quad db_2=\sum dz_2,\quad da_1=dz_2W_2^\top$
5. $dz_1=da_1\odot\mathbf 1[z_1>0]$
6. $dW_1=X^\top dz_1,\quad db_1=\sum dz_1$

### 2.6 Regularisation and optimisers

- **L2:** adds $\tfrac{\lambda}{2}\sum\lVert W\rVert^2$ to the loss, so $dW \mathrel{+}= \lambda W$. Biases are excluded.
- **Inverted dropout:** multiply activations by a mask $m_i\in{0,,1/(1-p)}$ with $E[m_i]=1$, so no rescaling is needed at test time. The backward pass multiplies by the same mask.
- **SGD:** $\theta\leftarrow\theta-\eta g$.
- **Adam:** $m\leftarrow\beta_1m+(1-\beta_1)g$ and $v\leftarrow\beta_2v+(1-\beta_2)g^2$. With $\hat m=m/(1-\beta_1^t)$ and $\hat v=v/(1-\beta_2^t)$, the update is $\theta\leftarrow\theta-\eta,\hat m/(\sqrt{\hat v}+\epsilon)$, using $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.

---

## 3. Proof of Correctness: Gradient Check

For random entries of every parameter I compared the analytic gradient with the centered difference

$$\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon},\quad \epsilon=10^{-5}$$

on 10 training images, using relative error $|a-n|/\max(|a|+|n|,10^{-12})$. A Taylor expansion shows the centered difference has $O(\epsilon^2)$ error, versus $O(\epsilon)$ for a one-sided difference.

|Parameter|$W_1$|$b_1$|$W_2$|$b_2$|$W_3$|$b_3$|
|---|---|---|---|---|---|---|
|Max relative error|6.4e-8|3.7e-10|9.7e-9|4.9e-9|4.6e-8|8.2e-10|

> [!success] Result The overall maximum relative error is **6.4e-8**, below the 1e-7 threshold, so backprop is correct. Entries where both gradients are exactly 0 (dead ReLUs, always-black border pixels) trivially agree.

Other sanity checks:

- The He init std was 0.0506, against 0.0505 expected.
- About 50% of ReLUs were inactive at initialisation.
- Zeros init gave a loss of exactly $\ln 10=2.3026$.
- Logits of 1000 gave a finite loss, with no NaN.

---

## 4. Experiments and Results

All runs use 784-256-128-10, 10 epochs, batch size 128 and seed 0. Metrics are validation metrics unless stated otherwise.

### 4.1 SGD vs Adam (convergence)

|Optimiser|Epoch to 95%|Epoch to 97%|Final val acc|Final val loss|
|---|---|---|---|---|
|SGD, lr 0.1|3|9|97.01%|0.0982|
|SGD, lr 0.5|2|5|97.78%|0.0883|
|Adam, lr 1e-3|1|4|97.62%|0.0900|

At the default lr of 0.1, Adam converges clearly faster. A tuned SGD (lr 0.5) nearly matches it. The honest conclusion is that **Adam is much less sensitive to the learning rate**, not that it is intrinsically faster. Epoch counts have one-epoch resolution.

![[../results/convergence.png]]

### 4.2 Learning-rate sweep (SGD)

|lr|0.001|0.01|0.05|0.1|0.5|1.0|
|---|---|---|---|---|---|---|
|Val acc|85.29%|93.16%|96.41%|97.01%|**97.78%**|94.90% (best epoch 95.82%)|

Small rates underfit within 10 epochs. lr 1.0 is at the edge of stability: it is noisy and degrades.

### 4.3 Initialisation

|Method|Zeros|Xavier|He|
|---|---|---|---|
|Val acc|11.07%|97.00%|97.01%|

> [!warning] Why zeros fails
> With $W=0$, $a_2=0$, so $dW_3=0$. Also $da_2=dz_3W_3^\top=0$, so every gradient except $db_3$ vanishes. The network learns only class frequencies (loss 2.3022, accuracy 11.07%). Xavier and He are indistinguishable at this depth.

### 4.4 Regularisation

|Setting|none|L2 1e-4|L2 1e-3|Dropout 0.2|Dropout 0.5|
|---|---|---|---|---|---|
|Val acc|97.01%|96.90%|96.92%|97.19%|96.39%|

The differences of about 0.2% are comparable to the $\approx0.17\%$ standard error on 10,000 samples, so I cannot claim a real effect. Dropout 0.5 clearly underfits in 10 epochs. Validation loss for L2 runs includes the penalty term, so I compared accuracy only.

### 4.5 Batch size

|Batch size|32|128|512|2048|
|---|---|---|---|---|
|Val acc|97.70%|97.01%|95.19%|91.20%|

Smaller batches do better here, but they also make many more updates in the same 10 epochs. This is **not** evidence that small batches generalise better.

### 4.6 Final model

Three candidates were trained for 20 epochs:

|Candidate|Val acc|
|---|---|
|SGD lr 0.5|97.97%|
|Adam 1e-3|97.75%|
|Adam 1e-3 + dropout 0.2|97.86%|

SGD lr 0.5 was chosen on validation. **Test accuracy is 98.21%** (test loss 0.0775), consistent with validation, so there is no sign of overfitting the validation set.

---

## 5. Error Analysis

![[../results/confusion.png]]
![[../results/misclassified.png]]

Per-class test accuracy ranges from 99.38% (digit 1) and 99.29% (digit 0) down to 97.43% (8) and 97.32% (9).

|Confusion (true → predicted)|Count|
|---|---|
|5 → 3|10|
|4 → 9|10|
|7 → 2|6|
|8 → 3|6|
|6, 9, 2 → 4|5 each|

> [!note] Hypotheses (verify against the misclassified images)
> 
> - **5/3 and 8/3:** these digits share the same lower curve, so an open 5 or a flattened 8 looks like a 3 in pixel space.
> - **4/9:** an open-topped 4 resembles a 9 whose loop is not fully closed. The closure is only a few pixels.
> - **7/2:** a 7 with a curved stem or crossbar is close to a 2.
> - **Architectural cause:** the network flattens the image, so it has no notion of local shape or translation and judges similarity from pixel overlap alone.
> - **Asymmetry:** 4→9 is 10 but 9→4 is 5. This may mean the decision boundary sits closer to the 4 region, but the counts are too small to over-interpret.

---

## 6. Limitations

- **Single seed.** Most experiments use one seed, and differences of about 0.2% are within sampling noise. The SGD vs Adam and regularisation conclusions are tentative. Multiple seeds with mean ± std would be needed.
- **Confounds.** The batch-size comparison changes the number of updates, and the learning rate was not rescaled. All runs had a fixed 10-epoch budget.
- **Reported L2 loss.** Validation loss for L2 runs includes the penalty, so it is not comparable with other runs.
- **Scope.** MNIST is nearly saturated, so differences between initialisations and regularisers are small. Fashion-MNIST would separate them better. Confusion counts are small (5 to 10), so the error analysis is qualitative. I used no convolutions, learning-rate schedules or early stopping.
- **Gradient-check coverage.** Only 5 random entries per parameter were tested, on 10 samples. ReLU kinks can make finite differences unreliable for individual entries.