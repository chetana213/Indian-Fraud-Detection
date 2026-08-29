const API_URL = "http://127.0.0.1:8000";

const form = document.getElementById("riskForm");
const predictBtn = document.getElementById("predictBtn");
const errorBox = document.getElementById("error");
const apiStatus = document.getElementById("apiStatus");

const emptyState = document.getElementById("emptyState");
const result = document.getElementById("result");
const decisionBadge = document.getElementById("decisionBadge");
const riskScore = document.getElementById("riskScore");
const riskLevel = document.getElementById("riskLevel");
const fraudProbability = document.getElementById("fraudProbability");
const meterFill = document.getElementById("meterFill");

async function checkApi() {
    try {
        const response = await fetch(`${API_URL}/`);
        if (!response.ok) throw new Error();
        apiStatus.textContent = "API Online";
        apiStatus.className = "status online";
    } catch {
        apiStatus.textContent = "API Offline";
        apiStatus.className = "status offline";
    }
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorBox.textContent = "";
    predictBtn.disabled = true;
    predictBtn.textContent = "Assessing...";

    const body = {
        step: Number(document.getElementById("step").value),
        amount: Number(document.getElementById("amount").value),
        age: document.getElementById("age").value,
        gender: document.getElementById("gender").value,
        category: document.getElementById("category").value
    };

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(body)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail ? JSON.stringify(data.detail) : "Prediction failed.");
        }

        showResult(data);
    } catch (error) {
        errorBox.textContent =
            "Could not connect to the prediction API. Make sure FastAPI is running on port 8000.";
        console.error(error);
    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Assess Transaction";
    }
});

function showResult(data) {
    emptyState.classList.add("hidden");
    result.classList.remove("hidden");

    const probabilityPercent = data.fraud_probability * 100;

    riskScore.textContent = Number(data.risk_score).toFixed(2);
    fraudProbability.textContent = `${probabilityPercent.toFixed(2)}%`;
    riskLevel.textContent = `${data.risk_level} RISK`;

    decisionBadge.textContent = data.decision;
    decisionBadge.className = "decision";

    if (data.decision === "ALLOW") {
        decisionBadge.classList.add("allow");
    } else if (data.decision === "TRIGGER_2FA") {
        decisionBadge.classList.add("challenge");
    } else {
        decisionBadge.classList.add("block");
    }

    meterFill.style.width = `${Math.min(probabilityPercent, 100)}%`;
}

checkApi();
