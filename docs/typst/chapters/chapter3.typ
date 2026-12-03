// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= System specifications
<system-specifications>
== Software requirements
<software-requirements>
We use Python 3.11 or later. The uv environment manager, version 0.9.8 or later, installs dependencies at fixed versions.

We use PyTorch for training and inference, MONAI for medical imaging operations, and NiBabel and SimpleITK for image files and geometry. We get our pretrained models using PEFT with Transformers.

Working with pretrained models required the official BrainIAC (one of the frozen decoders we use during our experiments) weights. Training ran on an RTX 5090 with 32 gigabytes of VRAM and 96 gigabytes of system memory.
