class RiskAssessor:
    """
    Module 3 - Intelligent Driver Risk Assessment

    Combines:
    - Drowsiness score from Module 1
    - Distraction score from Module 2

    Produces:
    - Overall risk score
    - Risk level: LOW / MEDIUM / HIGH
    """

    def __init__(
        self,
        drowsiness_weight=0.55,
        distraction_weight=0.45
    ):
        self.drowsiness_weight = drowsiness_weight
        self.distraction_weight = distraction_weight

    def calculate_risk(
        self,
        drowsiness_score,
        distraction_score
    ):
        """
        Calculate overall driver risk.

        Drowsiness is given slightly higher weight because
        prolonged drowsiness is a critical driving risk.
        """

        # Keep input values between 0 and 100
        drowsiness_score = max(
            0.0,
            min(100.0, float(drowsiness_score))
        )

        distraction_score = max(
            0.0,
            min(100.0, float(distraction_score))
        )

        # Weighted risk calculation
        overall_score = (
            drowsiness_score * self.drowsiness_weight
            + distraction_score * self.distraction_weight
        )

        overall_score = max(
            0.0,
            min(100.0, overall_score)
        )

        # Risk classification
        if overall_score >= 60:
            risk_level = "HIGH"

        elif overall_score >= 30:
            risk_level = "MEDIUM"

        else:
            risk_level = "LOW"

        return {
            "drowsiness_score": round(drowsiness_score, 1),
            "distraction_score": round(distraction_score, 1),
            "overall_risk_score": round(overall_score, 1),
            "risk_level": risk_level
        }

    def get_recommendation(self, risk_level):
        """
        Generate a simple recommendation based on risk level.
        """

        if risk_level == "HIGH":

            return "Immediate driver attention required."

        elif risk_level == "MEDIUM":

            return "Driver should remain alert and avoid distraction."

        else:

            return "Driver condition appears normal."

    def format_report(self, result):
        """
        Generate a readable risk-assessment report.
        """

        recommendation = self.get_recommendation(
            result["risk_level"]
        )

        report = (
            "\n"
            "========================================\n"
            "       DRIVER RISK ASSESSMENT\n"
            "========================================\n"
            f"Drowsiness Score  : "
            f"{result['drowsiness_score']:.1f}%\n"
            f"Distraction Score : "
            f"{result['distraction_score']:.1f}%\n"
            "----------------------------------------\n"
            f"Overall Risk Score: "
            f"{result['overall_risk_score']:.1f}%\n"
            f"Risk Level        : "
            f"{result['risk_level']}\n"
            "----------------------------------------\n"
            f"Recommendation    : {recommendation}\n"
            "========================================\n"
        )

        return report