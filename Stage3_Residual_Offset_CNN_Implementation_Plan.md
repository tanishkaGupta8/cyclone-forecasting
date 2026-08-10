# Implementation Plan: Stage 3 Residual Offset CNN Refinement & ROI Visualizer

Refining Stage 3 CNN Regression to predict residual offset vectors $(\Delta x, \Delta y)$ relative to Stage 1 crop centers, preserving $4 \times 4$ spatial feature maps, rebalancing loss with Wing + Smooth-L1, initializing near-zero residual corrections, and displaying all diagnostic overlays directly on the cropped ROI images from `e:\BTP\cropped`.

## User Review Required

> [!IMPORTANT]
> - **Cropped ROI Display**: Visual diagnostics will be displayed **directly on the cropped ROI images** from `e:\BTP\cropped` (not full satellite frames). Text metrics are placed **below the image** in the figure footer.
> - **Residual Offset Prediction $(\Delta x, \Delta y)$**: The CNN is converted from absolute coordinate prediction to residual offset regression relative to Stage 1 crop centers $(0.5, 0.5)$:
>   $$\Delta x = \frac{x_{\text{gt}} - x_{\text{stage1}}}{W_{\text{crop}}}, \quad \Delta y = \frac{y_{\text{gt}} - y_{\text{stage1}}}{H_{\text{crop}}}$$
>   Predicted center inside crop: $u_{\text{pred}} = 0.5 + \Delta \hat{x}, \quad v_{\text{pred}} = 0.5 + \Delta \hat{y}$.
> - **Preserving $4 \times 4$ Spatial Features**: Replaces $1 \times 1$ Global Average Pooling with `AdaptiveAvgPool2d((4, 4))` to retain spatial orientation and eye wall geometry before the dense regression head.
> - **Rebalanced Loss (Wing + Smooth L1)**: Eliminates MSE loss (whose gradients vanish near zero) and uses Wing Loss + Smooth L1 Loss.
> - **Near-Zero Output Initialization**: Final linear layer weights are initialized with small variance ($\text{std}=0.001$) and zero bias so initial predictions default to zero correction $(\Delta x=0, \Delta y=0)$, leaving accurate Stage 1 centers undisturbed unless cloud gradients dictate a shift.

## Open Questions

> [!NOTE]
> All directives clarified by user.

## Proposed Changes

### Core Pipeline Components

#### [MODIFY] [claude_regression_optimized.py](file:///e:/BTP/claude_regression_optimized.py)

Re-architect `claude_regression_optimized.py` with the following 4 targeted modifications:

1. **Residual Target Offset Formulation (`build_dataset_from_crops`)**:
   - Calculates target residual offset relative to Stage 1 crop center:
     $$\Delta x_{\text{gt}} = \frac{x_{\text{gt}} - x_{\text{stage1}}}{W_{\text{crop\_orig}}}, \quad \Delta y_{\text{gt}} = \frac{y_{\text{gt}} - y_{\text{stage1}}}{H_{\text{crop\_orig}}}$$
   - Dataset target tensor becomes $[\Delta x_{\text{gt}}, \Delta y_{\text{gt}}] \in [-0.5, 0.5]$.

2. **Spatial Preservation & Near-Zero Head Initialization (`CycloneCenterNet`)**:
   - Replaces `AdaptiveAvgPool2d(1)` with `AdaptiveAvgPool2d((4, 4))` to preserve spatial structure.
   - Dense Head: `Linear(256 * 4 * 4, 128) -> SiLU -> Dropout(0.2) -> Linear(128, 2) -> Tanh() * 0.5`.
   - Final `Linear` layer initialized with `nn.init.normal_(weight, std=0.001)` and `nn.init.zeros_(bias)`.

3. **Rebalanced Loss Function (`total_loss`)**:
   - Removes MSE component to prevent vanishing gradients near zero:
     $$\mathcal{L} = \text{WingLoss}(\Delta \hat{x}, \Delta x_{\text{gt}}) + 2.0 \cdot \text{SmoothL1Loss}(\Delta \hat{x}, \Delta x_{\text{gt}})$$

4. **ROI Crop Visualizer & Text Below Image (`evaluate_and_visualize`)**:
   - Displays the cropped ROI image directly from `e:\BTP\cropped` in clean, natural grayscale.
   - Plots markers inside the ROI crop:
     - **Blue Cross (+)**: Stage 1 Input Center (Center of crop $(0.5, 0.5)$)
     - **Green Circle (o)**: Ground Truth Center inside crop
     - **Red Cross (x)**: Stage 3 CNN Refined Predicted Center
   - Formats error text and legend **below the image** in the figure footer:
     `Stage 1 Coarse Error: X.X px | Stage 3 CNN Refined Error: Y.Y px | Refinement: Z.Z%`

---

## Verification Plan

### Automated Verification
- Run `python claude_regression_optimized.py`.
- Verify clean CNN training over 80 epochs with Wing + Smooth-L1 loss.
- Evaluate benchmark accuracy specifically on organized storm classes (Cyclonic Storm, Severe Cyclonic Storm, Extremely Severe Cyclonic Storm, Super Cyclone).
- Confirm that Stage 3 consistently reduces distance error compared to Stage 1 on organized storms.

### Manual & Visual Verification
- Inspect generated visual diagnostics in `claude_regression_outputs/`.
- Confirm that:
  1. Visuals are rendered **directly on the cropped ROI images** from `e:\BTP\cropped`.
  2. Metrics text is neatly rendered **below the image frame**.
  3. On organized cyclone classes, Red crosshair (Stage 3 Refined) is closer to Green circle (Ground Truth) than Blue crosshair (Stage 1 Input).
