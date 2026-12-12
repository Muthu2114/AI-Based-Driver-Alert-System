from src.risk_assessment.risk_assessor import RiskAssessor


def main():

    print("\n")
    print("=" * 55)
    print("       MODULE 3 - DRIVER RISK ASSESSMENT")
    print("=" * 55)

    # --------------------------------------------------
    # Create risk assessment engine
    # --------------------------------------------------

    assessor = RiskAssessor(
        drowsiness_weight=0.55,
        distraction_weight=0.45
    )

    print("\nRisk Assessment Engine: READY")
    print("Drowsiness Weight     : 55%")
    print("Distraction Weight    : 45%")

    # --------------------------------------------------
    # Demo scenarios
    #
    # These values represent outputs that would normally
    # come from Module 1 and Module 2.
    # --------------------------------------------------

    scenarios = [
        {
            "name": "Scenario 1 - Normal Driving",
            "drowsiness": 10,
            "distraction": 5
        },
        {
            "name": "Scenario 2 - Moderate Risk",
            "drowsiness": 45,
            "distraction": 35
        },
        {
            "name": "Scenario 3 - High Risk",
            "drowsiness": 80,
            "distraction": 70
        }
    ]

    # --------------------------------------------------
    # Process scenarios
    # --------------------------------------------------

    for scenario in scenarios:

        result = assessor.calculate_risk(
            drowsiness_score=scenario["drowsiness"],
            distraction_score=scenario["distraction"]
        )

        print("\n")
        print("-" * 55)
        print(scenario["name"])
        print("-" * 55)

        print(
            f"Drowsiness Score  : "
            f"{result['drowsiness_score']:.1f}%"
        )

        print(
            f"Distraction Score : "
            f"{result['distraction_score']:.1f}%"
        )

        print(
            f"Overall Risk Score: "
            f"{result['overall_risk_score']:.1f}%"
        )

        print(
            f"Risk Level        : "
            f"{result['risk_level']}"
        )

        print(
            f"Recommendation    : "
            f"{assessor.get_recommendation(result['risk_level'])}"
        )

    print("\n")
    print("=" * 55)
    print("Module 3 test completed successfully.")
    print("=" * 55)


if __name__ == "__main__":
    main()