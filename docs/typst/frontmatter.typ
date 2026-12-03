#let acknowledgements = {
  [
    = Acknowledgements
    
    The satisfaction that accompanies successful completion of any task would be incomplete without mention of people who made it possible, and whose constant encouragement and guidance have been source of inspiration throughout the course of this project work.
    
    We offer our sincere pranams at the lotus feet of *"AMMA", MATA AMRITANANDAMAYI DEVI* who showered her blessing upon us throughout the course of this project work.
    
    We owe our gratitude to *Prof. Manoj P*., Director, Amrita Vishwa Vidyapeetham Bengaluru Campus. We would like to place our heartfelt gratitude to *Dr. Gopalakrishnan E.A.*, Principal, Amrita School of Computing and Amrita School of Artificial Intelligence, Bengaluru for his valuable support and inspiration.
    
    	It is a great pleasure to express our gratitude and indebtedness to our project guide *Dr. Manju Venugopalan*, Assistant Professor (Sl. Gd.), Department of Computer Science and Engineering, Amrita School of Computing, Bengaluru for her valuable guidance, encouragement, moral support, and affection throughout the project work.
     
    	We would like to express our gratitude to project panel members for their suggestions, encouragement, and moral support during the process of project work and all faculty members for their academic support. Finally, we are forever grateful to our parents, who have loved, supported and encouraged us in all our endeavors.
  ]
}

#let abstract = [
This study examines anatomical state estimation and prediction for longitudinal glioma MRI. We test methods across three data sets: LUMIERE as the main set, SAILOR to evaluate transfer data, and MU-Glioma-Post for postoperative masks to evaluate a specific capability of our methods. Following glioma patient development over time requires more than simple MRI scans that are learned in isolation. A good signal for glioma development is understanding how anatomy changes over time. The motivating question is whether we can build a useful representation of the patient's current anatomy and whether adding the history of the patient makes the representation richer for predicting future anatomy. For current anatomy estimation, providing segmentation masks of MRI data reduced current-volume error from 1.500 to 1.115 log1p(mm³) on LUMIERE. Cavity supervision reduced MU core volume from 8.043 mL to 1.666 mL in terms of error. For missing sequence reconstruction, we show that adding T2 reduced FLAIR error for lesion regions by 30.88%, while adding high resolution spatial features reduced it by another 16.09% against the same architecture without those features. For forecasting (predicting anatomy for future visits), results depended on the goal: predicting future regional volumes had 2.68% and 10.07% higher error than persistence on LUMIERE and MU, respectively. A current-only MU model improved 24-week FLAIR-abnormality Dice by 0.01264 over persistence on 22 development targets. Finally, for adaptive acquisition, fixed and learned policies chose the same order of MRI sequences for every assessment visit; the new observer improved missing-FLAIR completion and reduced all-sequence anatomy Dice. In summary, earlier MRI history does not provide a consistent, practically useful forecasting gain over matched current-only models.
]
