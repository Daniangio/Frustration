# References and Technical Resources

This file records the main literature and software references used to formulate the project. URLs are provided so an LLM can retrieve the current versions and verify details.

## Enhanced sampling and OPES

1. Barducci, A.; Bussi, G.; Parrinello, M. **Well-Tempered Metadynamics: A Smoothly Converging and Tunable Free-Energy Method.** Phys. Rev. Lett. 2008, 100, 020603. DOI: https://doi.org/10.1103/PhysRevLett.100.020603

2. Invernizzi, M.; Parrinello, M. **Rethinking Metadynamics: From Bias Potentials to Probability Distributions.** J. Phys. Chem. Lett. 2020, 11, 2731–2736. DOI: https://doi.org/10.1021/acs.jpclett.0c00497

3. Invernizzi, M.; Piaggi, P. M.; Parrinello, M. **Unified Approach to Enhanced Sampling.** Phys. Rev. X 2020/related OPES methodology literature. Verify the exact version and citation used by the implementation before publication.

4. Bonomi / Invernizzi / related OPES literature and the current PLUMED OPES documentation: https://www.plumed.org/doc-v2.10/user-doc/html/_add_mod.html and https://www.plumed.org/doc-v2.10/user-doc/html/_bias.html

5. Dama, J. F.; Parrinello, M.; Voth, G. A. **Well-Tempered Metadynamics Converges Asymptotically.** Phys. Rev. Lett. 2014, 112, 240602. DOI: https://doi.org/10.1103/PhysRevLett.112.240602

## Kinetic frustration and protein frustration

6. Savol, A. J.; Chennubhotla, C. S. **Quantifying the Sources of Kinetic Frustration in Folding Simulations of Small Proteins.** J. Chem. Theory Comput. 2014, 10, 2964–2974. DOI: https://doi.org/10.1021/ct500361w

7. Jenik, M.; et al. **FrustratometeR: an R-package to compute local frustration in protein structures, point mutants and MD simulations.** Bioinformatics 2021. PubMed: https://pubmed.ncbi.nlm.nih.gov/33720293/

8. Current Frustratometer documentation: https://frustratometer.readthedocs.io/en/latest/

## Learned slow modes / reaction coordinates

9. Mardt, A.; Pasquali, L.; Wu, H.; Noé, F. **VAMPnets for deep learning of molecular kinetics.** Nat. Commun. 2018, 9, 5. DOI: https://doi.org/10.1038/s41467-017-02388-1

10. Mardt / Wu / Noé / related SRV/VAMP work. **Nonlinear discovery of slow molecular modes using state-free reversible VAMPnets.** J. Chem. Phys. 2019, 150, 214114. DOI: https://doi.org/10.1063/1.5092521

11. Husic, B. E.; Pande, V. S. **Markov State Models: From an Art to a Science.** J. Am. Chem. Soc. 2018, 140, 2386–2396. DOI: https://doi.org/10.1021/jacs.7b09247

12. Wehmeyer / Noé and related variational conformational dynamics work. See the variational approach literature and alanine-dipeptide examples, e.g. https://doi.org/10.1063/1.5092521

13. **Past–future information bottleneck for sampling molecular reaction coordinate simultaneously with thermodynamics and kinetics.** Nat. Commun. 2019. https://www.nature.com/articles/s41467-019-11405-4

## Adaptive sampling + OPES

14. **Enhanced Sampling of Biomolecular Slow Conformational Transitions Using Adaptive Sampling and Machine Learning.** J. Chem. Theory Comput. 2024. DOI: https://doi.org/10.1021/acs.jctc.4c00764

This is particularly relevant because it combines CV-free adaptive sampling, KTICA, and OPES on alanine dipeptide and deca-alanine.

## Uncertainty / information-driven exploration

15. Recent literature on uncertainty-based CVs and active exploration should be reviewed before final publication positioning. Search current work using the phrases `uncertainty collective variable enhanced sampling`, `surprise CV molecular dynamics`, and `active learning enhanced sampling`.

16. Li, X.; Schwalbe-Koda, D. **Information content is a general-purpose collective variable for enhanced sampling.** J. Chem. Phys. 2026, 165, 164102. DOI: https://doi.org/10.1063/5.0355418

This is a critical current competitor because it performs blind exploration using information-changing configurations rather than predefined reaction coordinates.

## Committor learning

17. Contreras Arredondo, S.; et al. **Learning the committor without collective variables.** Nature Computational Science 2026, 6, 350–357. https://www.nature.com/articles/s43588-026-00958-2

This is important for positioning the project: direct committor learning is already an active frontier, so the proposed contribution should not be framed merely as another coordinate-free learned reaction coordinate.

## OpenMM

18. OpenMM project: https://github.com/openmm/openmm

19. OpenMM user guide: https://docs.openmm.org/latest/userguide/

20. OpenMM Python API, `CustomCVForce`: https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomCVForce.html

21. OpenMM integrator documentation: https://docs.openmm.org/latest/userguide/theory/04_integrators.html

22. OpenMM-PLUMED plugin: https://github.com/openmm/openmm-plumed

The current OpenMM-PLUMED project documents compatibility with OpenMM >= 8.1 for the v2 plugin and exposes `PlumedForce` for connecting PLUMED calculations to an OpenMM `System`.

## PLUMED and neural-network CVs

23. PLUMED manual: https://www.plumed.org/doc-v2.10/

24. PLUMED OPES module: https://www.plumed.org/doc-v2.10/user-doc/html/_add_mod.html

25. PLUMED PYTORCH module: https://www.plumed.org/doc-v2.10/user-doc/html/_p_y_t_o_r_c_h.html

The PYTORCH module loads TorchScript models and can expose their outputs as collective variables. This makes it a practical bridge between a Python/PyTorch frustration model and a production biasing engine, subject to LibTorch compatibility in the local environment.

## Implementation references

26. OpenMM custom force documentation: https://docs.openmm.org/latest/userguide/theory/03_custom_forces.html

27. OpenMM custom integrator documentation: https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomIntegrator.html

## Reading order for an LLM or collaborator

Recommended order:

1. Savol & Chennubhotla — kinetic frustration.
2. Invernizzi & Parrinello — OPES.
3. VAMP/SRV — learned slow modes.
4. Past-future information bottleneck.
5. Adaptive sampling + KTICA + OPES.
6. Information-content CV (2026).
7. Direct committor learning without CVs (2026).
8. OpenMM and OpenMM-PLUMED documentation.

The key positioning question after this reading should be:

> What information is contained in failed persistent local motion that is not already captured by slow modes, uncertainty, information content, novelty, or committor estimates?

The project should not proceed to large-scale protein experiments until this question has a concrete empirical answer.
