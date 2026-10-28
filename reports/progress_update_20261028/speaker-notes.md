# CNN and ViT progress update — speaker notes

## Slide 1

I found that the smaller ImageNet download had already cut each photograph into a centered square. The models never received the missing edges. This is different from a model secretly reading only a tiny middle patch: both models processed the whole input they were given.

The example is the same Persian-cat photograph in all three panels. The original is 450 by 342 pixels. A centered 342 by 342 square leaves out 24% of its area. The middle panel contains the actual old cached pixels; it is not a simulated crop. The new panel returns to the original photograph, shrinks it without changing its proportions, and adds padding.

This correction preserves the field of view. It does not guarantee a higher accuracy: at the same 128 by 128 input size, the animal may occupy fewer pixels. I am keeping the earlier models and results so I can compare the two pipelines honestly.

The original 100,808-image Open Images experiment was a separate dataset and used square resizing, not this ImageNet provider crop. The crop finding here applies specifically to the later ImageNet 128 scaling experiments.

## Slide 2

A pixel is one colored square stored as red, green and blue numbers. Resizing combines nearby colors into fewer squares. For this actual 500 by 375 dog photo, fitting the whole picture makes 128 by 96 pixels. Adding 16 pixels above and below produces the 128 by 128 canvas required by the models. This keeps the picture's proportions and all its edges, while still losing fine detail from shrinking.

Both models receive the same normalized color values. The CNN scans the whole canvas with learned filters. Pooling combines features into successively smaller grids, and the final score averages all final locations. Its last local features cover 22 by 22 input pixels, which helps explain why local textures may matter.

The ViT splits the entire canvas into an 8 by 8 grid:64 tiles, each 16 by 16 pixels. It turns each tile into a list of numbers, adds position information, and lets attention mix information between tiles. A separate learned summary token produces the final scores. That summary is not the first image patch. The CNN and ViT are trained separately; this project is not yet a fused hybrid model.

The updated preprocessing and numerical settings are saved with the checkpoint and checked during prediction and heatmap generation. The pictures on this slide demonstrate the corrected input, not the output of a newly trained full-frame model.

## Slide 3

These are the actual results from the eight completed, provider-cropped ImageNet experiments. An independent audit recomputed the metrics from all 50,000 saved test predictions and checked checkpoint hashes, class counts, image coverage, update counts and validation selection.

I trained both architectures from random starting weights on the Windows RTX 5070 Ti using CUDA. The recipe used seed 42, batch 256, AdamW, BF16 mixed precision, mild color changes and horizontal flips. The 100,000 and 1,000,000 image runs used ten epochs. The smaller runs used 125 and 13 epochs so they reached at least 500 optimizer updates. These were repeated presentations of the same unique images, not additional unique photos.

The best checkpoint was chosen using separate validation data. At one million images, CNN selected epoch 6 and ViT selected epoch 10. The full test contained 250 domestic-cat labels and 49,750 other labels. These are other primary ImageNet classes; a negative label does not prove there is no incidental cat somewhere in the photo.

Balanced accuracy gives cat and non-cat recall equal importance. F1 balances missed cats and false alarms. Macro F1 averages F1 for the two classes. AUC measures how well cats rank above other images across thresholds. These numbers remain historical cropped-input results while the corrected runs are pending.

## Slide 4

The historical curves improved as the training set grew under this recipe. At one million images, balanced accuracy was 79.67% for CNN and 73.46% for ViT. Their AUC values were 0.8721 and 0.8080. These are the full 50,000-rowtest results; the alternate balanced 500-image view has slightly different values and is not mixed into this graph.

The important catch is the number of positive examples. The four training sizes contained only 5,50,500 and 5,000 domestic-cat photos. A million total images therefore does not mean a million examples of cats. The models were also small and trained from scratch, and the larger sets received more optimizer updates. One seed and one recipe do not establish that one architecture always wins.

Raw accuracy is particularly misleading here. Since 99.5% of the test labels are other classes, always saying not-cat gives 99.5% accuracy and finds no cats. The one-thousand-image ViT achieved 97.95% accuracy but only 50.42% balanced accuracy and 0.4700 AUC. At one million, only 2.85% of CNN cat alerts and 1.35% of ViT cat alerts were correct at the fixed decision rule. False alarms matter when cats are rare.

The reported one-million-image training durations are the sums of epoch timers:17.25 minutes for CNN and 10.07 for ViT. Including validation, saving and testing, the runs took 17.69 and 10.58 minutes. Downloading, decoding and auditing are additional work and are not included.

## Slide 5

These are real heatmaps from the selected previous million-image models. The top row is a correctly identified Persian cat. The bottom row is a Shetland sheepdog that both models incorrectly called a cat. The image inputs are the old provider-cropped 128 by 128 pictures.

Grad-CAM estimates which CNN feature regions support its cat score. Here it highlights parts of the face, fur and chair. Attention rollout traces how information can flow through the ViT tiles to its final summary. Rollout is class agnostic: a bright tile does not mean the model identified a cat there. Each visualization has its own scale, so brightness should not be quantitatively compared between maps.

The last two columns hide one 16 by 16 tile at a time and measure the cat-score change. Red means the score falls when that tile is hidden; blue means it rises. This is a useful check, but the artificial mask can itself create an unfamiliar image and change the model's behavior.

The cat scores are uncalibrated softmax values, not probabilities of being correct. Both models assign very high cat scores to the dog, even with bright regions around its head. A heatmap can therefore help reveal a mistake without proving what the model understands. These two selected examples do not estimate how often this happens. New full-frame explanations will also check whether the model is relying on padding.

## Slide 6

I moved the project into one private GitHub repository and configured GitHub Desktop on both computers. The screenshot is an actual Mac GitHub Desktop capture showing this repository and its correction history. The workflow is to pull the latest code, make changes, commit and push, then pull on the other computer. Bidirectional syncing was verified.

Three independent reviews checked the full-photo data pipeline, training and evaluation logic, and useful GPU efficiency. The Windows suite passed 74 tests; two existing symlink-permission tests were skipped. The new checks require matching preprocessing and numerical settings, verify data and code hashes, and block quality runs from starting with edited executable source.

The table shows a measured speed pilot on 51,200 actual training photographs. Each configuration used three warmed trials, at least 400 updates and five measured seconds. The safe runtime changes reduced CPU waiting and reused normalization constants, while the numerical update remained equivalent. Throughput improved about 2.6% for CNN and 7.4% for ViT. This measures warmed pipeline speed, not accuracy, cold-start cost or a theoretical maximum GPU utilization. A later clean-source confirmation produced similar results.

At this progress snapshot, Windows is still downloading the 153 GBoriginal-photo source. The corrected quality runs have not started. Next come complete source and cache checks, verified training and test memberships, a realistic full-cache GPU check, and then both models at 1,000,10,000,100,000 and 1,000,000 images. I will compare the old and new models on matched photos, produce new heatmaps and report positive or negative changes honestly. All real training stays on Windows CUDA, not the Mac.
