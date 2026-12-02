# Standard token explorer integration

Six measured examples share the existing trajectory selector with the 12 original natural rollouts (18 options). Removed the separate error-modal and trajectory-graph entry points. Old traceCase links redirect to the standard explorer.

Three new cases use native generation prefixes; three use legal reference prefixes with a frozen model single-step error. Reference prefixes are explicitly labeled. Pages end at prediction row q; no wrong output or later control tokens are consumed. Unfinished fields show only available tokens.

All positions and all six layers use complete FP32 causal softmax matrices, not the prior top-16 approximation. Typed-array views avoid duplicating dense data as JS-number arrays. Default selection is error row L5; earlier tokens and all layers work normally. Actual prediction and legal alternatives appear above the attention panel.

These are local CoT behavior examples, not final-answer accuracy evaluations.

Validation: six frozen argmax matches; comparison with saved top-16 entries within 2.82e-6; row sums within 4.77e-7 of one; downloaded SHA256 verified. Browser checks cover 18 choices, six cases and all six layers, row sums, source following, reverse reading, old-link redirection and mobile width.
