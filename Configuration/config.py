"""
File that contains all the configuration file reader
"""

import json

JSON_FILE: dict[str, any] = None

RQS = {
    "RQ1": "How to represent decision trajectories and formalize the reasoning of autonomous "
            "agents with neuro-symbolic architectures and argumentation graphs?",
    "RQ2": "Verification, Audit & Logical Consistency: "
            "How can hybrid constraints be combined to verify consistency and formally detect "
            "hallucinations in an autonomous agent?",
    "RQ3": "Dynamic Resolution & Self-Correction: "
            "What neuro-symbolic mechanisms and safeguards allow an agent to correct its "
            "trajectory following a formal inconsistency?",
}

SEED_FILTERS = [
    # RQ1 : représentation et formalisation du raisonnement
    "neuro-symbolic",
    "argumentation framework",
    "bipolar argumentation",
    "computational argumentation",
    "argument mining",
    "graph of thoughts",
    "reasoning graph",
    "reasoning traces",
    "agent trajectories",
    "knowledge representation",
    "autoformalization",
    "belief-desire-intention",
    # RQ2 : vérification, audit, cohérence
    "formal verification",
    "SMT solver",
    "first-order logic",
    "logical consistency",
    "hallucination detection",
    "chain-of-thought faithfulness",
    "process reward model",
    "step-level verification",
    "neuro-symbolic verification",
    "uncertainty quantification",
    "confidence calibration",
    "auditability",
    # RQ3 : correction dynamique, garde-fous
    "self-correction",
    "self-refinement",
    "metacognition",
    "runtime monitoring",
    "runtime verification",
    "runtime enforcement",
    "guardrails",
    "safety constraints",
    "error recovery",
    "replanning",
    "belief revision",
    "inconsistency handling",
]


def _load_config_file(config_file_path: str = "./Configuration.json") -> dict[str, any]:
    """
    Load Configuration file and store it in memory

    args :
        - config_file_path (str) --> The file path that leads to the configuration file in json format
    """
    global JSON_FILE

    loaded_configuration_file: dict[str, any] = None

    try:
        with open(config_file_path, "r") as config_file:
            loaded_configuration_file = json.loads(config_file.read())

        JSON_FILE = loaded_configuration_file

    except Exception as e:
        print("FATAL ERROR")
        print(e)
        print("EXITING THE WORKFLOW ...")
        exit(0)

    return loaded_configuration_file


def get_config_file() -> dict[str, any]:
    """
    Return the configuration file in python's dict format
    """

    global JSON_FILE

    return JSON_FILE if not None else _load_config_file()
