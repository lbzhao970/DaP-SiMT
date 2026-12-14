# Adaptive Policy with Wait-k Model for Simultaneous Translation

**Libo Zhao, Kai Fan, Wei Luo, Jing Wu, Shushu Wang, Ziqian Zeng, Zhongqiang Huang**

EMNLP 2023 · Main Conference · [Paper](https://aclanthology.org/2023.emnlp-main.293/) · [PDF](https://aclanthology.org/2023.emnlp-main.293.pdf) · [Citation](#citation)

**DaP-SiMT** learns when to translate and when to wait for more source text. It keeps a multi-path wait-k translation model frozen and trains a small policy network to predict how much the next-token distribution would change if the full source were available.

This repository contains a method overview, pseudocode, and figures from the paper. It does not include the original training or inference code or model checkpoints.

[Method](#method) · [Pseudocode](#pseudocode) · [Experimental setup](#experimental-setup) · [Results](#results) · [Limitations](#limitations)

## Method

A simultaneous translation system chooses between two actions. **READ** consumes one more source token. **WRITE** emits the next target token. A fixed wait-k policy reads $k$ tokens and then alternates between writing and reading. An adaptive policy can wait longer for an ambiguous phrase or translate sooner when the context is clear.

The paper first tests whether an existing multi-path wait-k model can translate well under an adaptive policy. When ITST makes the decisions and the wait-k model translates, the combination improves on fixed wait-k and is competitive with ITST itself (Figure 3). This motivates learning a policy separately from the translation model.

### Deriving supervision from a parallel sentence

Let $j$ be the number of source tokens already read and $t$ the index of the next target token. For each training pair, a fixed translation model predicts two distributions over the same target vocabulary, using the same reference target prefix in both cases (Eqs. 5–6).

$$
\begin{aligned}
p^{\mathrm{part}}_{t,j} &= p(y_t = \cdot \mid x_{\leq j}, y_{\lt t}) \\
p^{\mathrm{full}}_t &= p(y_t = \cdot \mid x, y_{\lt t})
\end{aligned}
$$

The divergence matrix stores $D_{t,j} = d(p^{\mathrm{part}}_{t,j}, p^{\mathrm{full}}_t)$. The main experiments use an offline translation model for these training labels and **cosine distance** for $d$. The paper also tests a multi-path wait-k model as the source of supervision.

| Measure for distributions $p$ and $q$ | Divergence $d(p,q)$ | Policy training loss |
|---|---|---|
| Cosine distance | $1 - \frac{p^\top q}{\lVert p\rVert_2 \lVert q\rVert_2}$ | Binary cross-entropy with continuous labels |
| Euclidean distance | $\lVert p-q\rVert_2$ | Mean squared error |
| KL divergence | $\sum_i p_i \log(p_i/q_i)$ | Mean squared error |

Here $p$ is the partial-source distribution and $q$ is the full-source distribution. Cosine similarity already divides by both L2 norms. With a threshold $\lambda$, the basic rule in Eq. 7 is to **WRITE when $D_{t,j} \lt \lambda$ and READ otherwise**.

<p align="center">
  <img src="figures/divergence_matrix.png" width="420" alt="Chinese-to-English divergence matrix. The red path moves right on READ and down on WRITE."><br>
  <em>Figure 4. Cosine distances for a Chinese-to-English sentence, with the decision path in red.</em>
</p>

**Reading the example.** At $\lambda = 0.2$, the first cell is 0.514, so the system reads another source token. The next cell is 0.000, so it writes “Machine”. On the second row, 0.269 triggers another READ and 0.054 triggers WRITE for “translation”.

### Predicting divergence during translation

At inference time the full source is unavailable. DaP trains one policy to predict the continuous value $\widehat D_{t,j}$ from the visible source and target prefixes (Eq. 8). Changing $\lambda$ then adjusts latency without retraining the policy. A larger threshold makes writing easier at a given step.

<p align="center">
  <img src="figures/architecture.png" width="460" alt="A frozen wait-k encoder and decoder feed an extra decoder layer and a regression head that predict the read or write decision."><br>
  <em>Figure 5. The translation model is frozen. Only the additional decoder layer and regression head are trained.</em>
</p>

The extra Transformer decoder layer attends to the frozen encoder states and takes the frozen decoder states as its target-side input. A two-layer regression head with a tanh activation converts the last output state to a scalar. For cosine distance, a sigmoid maps the scalar to the predicted distance.

## Pseudocode

### Learning the divergence predictor

For each training pair $(x,y)$, the teacher and the policy use the same reference target prefix. The policy predicts divergence from the visible source and target prefixes. The teacher supplies the training label by comparing the partial and full source contexts.

```text
Freeze the teacher and the multi-path wait-k translator

For each training pair (x, y):
    For each target position t:
        Y ← reference tokens before t
        q ← Teacher.next_distribution(x, Y)

        For each source prefix X = x[1..j]:
            p ← Teacher.next_distribution(X, Y)
            D[t, j] ← divergence(p, q)

            encoder, decoder ← Translator.hidden_states(X, Y)
            h ← Policy.extra_decoder_layer(decoder, encoder)
            score ← Policy.regression_head(last(h))

            If the measure is cosine distance:
                loss[t, j] ← binary_cross_entropy(sigmoid(score), D[t, j])
            Otherwise:
                loss[t, j] ← (score − D[t, j])²

    Update only the policy to minimize the mean loss over (t, j)
```

### Translating a stream

Here $X$ is the source prefix read so far and $Y$ is the translation emitted so far. The predicted distance is the sigmoid of the policy score for cosine distance and the raw score for the other two measures. Set $r_{\max} = \infty$ to disable the consecutive READ limit.

```text
X ← first source token
Y ← empty
reads ← 1

Repeat:
    If the source has ended or reads ≥ r_max:
        write ← true
    Otherwise:
        write ← predicted_distance(X, Y) < λ

    If write:
        token ← Translator.next_token(X, Y)
        If token = EOS and the source has ended:
            Return Y
        If token ≠ EOS:
            Append token to Y
            reads ← 0
            Continue

    Append the next source token to X
    reads ← reads + 1
```

The comparison follows Eq. 7. At exact equality, the equation chooses READ while Algorithm 1 in Appendix D allows WRITE. An early EOS triggers another READ so that no source tokens are skipped.

## Experimental setup

The paper uses Transformer models adapted from fairseq. Translation quality is measured by case-insensitive BLEU (higher is better) and latency by Average Lagging (AL, in tokens, lower is better).

| Direction | Training corpus | Validation | Test | Transformer | Max consecutive READs |
|---|---|---|---|---|---|
| Zh→En | WMT22 subset, 25M pairs | Unspecified in Section 5.1 | BSTC dev, 956 pairs | Big | Unlimited |
| De→En | WMT15, 4.5M pairs | newstest2013 | newstest2015 | Base | 4 |
| En→Vi | IWSLT15, 133K pairs | TED tst2012 | TED tst2013 | Small | Unlimited |

The Zh→En and De→En experiments use 32,000 BPE merge operations. En→Vi uses word-level tokens and replaces words occurring fewer than five times with `<unk>`.

## Results

<p align="center">
  <img src="figures/main_results.png" width="900" alt="BLEU versus Average Lagging for fixed wait-k, ITST, ITST-guided multi-path wait-k, and DaP-SiMT on three language pairs."><br>
  <em>Figure 6. Quality and latency across three translation directions. Mp denotes multi-path.</em>
</p>

DaP improves the overall quality–latency trade-off over fixed wait-k across all three translation directions. The gains are particularly clear at low latency. On En→Vi, for example, DaP reaches 29.31 BLEU at AL 1.99, while fixed wait-k reaches 29.40 BLEU at AL 3.93. At higher latency the two curves converge.

With the same multi-path wait-k translator, DaP generally outperforms the ITST-guided policy on Zh→En and En→Vi and achieves comparable results on De→En. See [Table 3](https://aclanthology.org/2023.emnlp-main.293.pdf#page=15) for the reported operating points.

### What the ablations show

The paper uses the Zh→En Transformer-Big model for the following analyses unless otherwise specified.

- **Supervision.** Offline and multi-path wait-k teachers yield similar curves, as do the three divergence measures.
- **Policy depth.** One and three extra decoder layers perform similarly. Removing the extra layer weakens the policy.
- **Consecutive READs.** Limiting consecutive READs helps De→En most. The effect is small on Zh→En and En→Vi, especially at low latency.
- **Prediction error.** At comparable latency, DaP produces lower negative log-likelihood than fixed wait-k. Using full-source divergence directly improves the results further. This oracle requires future input and serves only as an analysis tool.

## Limitations

The evaluation measures translation quality and latency along the resulting paths. It leaves direct evaluation of the divergence predictor and a wider range of policy architectures open. A threshold does not correspond to a unique AL value, so latency must be measured for the intended setting.

## Citation

```bibtex
@inproceedings{zhao-etal-2023-adaptive,
    title = "Adaptive Policy with Wait-k Model for Simultaneous Translation",
    author = "Zhao, Libo  and
      Fan, Kai  and
      Luo, Wei  and
      Jing, Wu  and
      Wang, Shushu  and
      Zeng, Ziqian  and
      Huang, Zhongqiang",
    editor = "Bouamor, Houda  and
      Pino, Juan  and
      Bali, Kalika",
    booktitle = "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing",
    month = dec,
    year = "2023",
    address = "Singapore",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.emnlp-main.293/",
    doi = "10.18653/v1/2023.emnlp-main.293",
    pages = "4816--4832"
}
```

## License

The original documentation and pseudocode are available under the [MIT License](LICENSE). Figures 4, 5, and 6 are reproduced from [Zhao et al. (2023)](https://aclanthology.org/2023.emnlp-main.293/), © 2023 Association for Computational Linguistics, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
