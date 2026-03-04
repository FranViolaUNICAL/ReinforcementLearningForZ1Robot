using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using System.IO;
using System.Globalization;

public class ClassicQLearningAgent : MonoBehaviour
{
    [Header("Hyperparameters")]
    public float alpha = 0.1f;         // Learning Rate
    public float gamma = 0.99f;        // Discount Factor
    public float epsilon = 0.2f;       // Esplorazione
    public float stepInterval = 0.05f; // Un po' più veloce visto che spostiamo solo un target

    [Header("Robot References")]
    public Transform ikTarget;         // La sferetta rossa (Il bersaglio dell'IK)
    public Transform targetCube;       // Il bersaglio finale (es. il cubo da toccare/afferrare)
    public Transform endEffector;      // La punta reale del robot (la pinza)

    [Header("Movement Settings (Task Space)")]
    public float moveStep = 0.02f;     // L'IA sposta la sferetta a scatti di 2 cm

    // Una "gabbia" virtuale per impedire all'IA di mandare la sferetta a chilometri di distanza
    public Vector3 minBounds = new Vector3(-0.5f, 0.628f, -0.5f);
    public Vector3 maxBounds = new Vector3(0.5f, 0.8f, 0.5f);

    [Header("Training Settings")]
    public int episodesIntervalForDebug = 10;
    public int maxStepsPerEpisode = 200;

    // --- LA Q-TABLE ---
    // Chiave = Stato testuale (es. "10_20_15"), Valore = Vettore di 6 azioni (±X, ±Y, ±Z)
    private Dictionary<string, float[]> qTable = new Dictionary<string, float[]>();
    private string savePath;

    // Memoria a breve termine
    private string lastState = null;
    private int lastAction = -1;
    private float timer = 0f;

    private int stepCount = 0;
    private int episodeCount = 0;

    void Start()
    {
        savePath = Application.dataPath + "/QTable_Z1_TaskSpace.csv";
        LoadQTable();
    }

    void OnApplicationQuit()
    {
        SaveQTable();
    }

    void FixedUpdate()
    {
        timer += Time.fixedDeltaTime;
        if (timer >= stepInterval)
        {
            TrainingStep();
            timer = 0f;
        }
    }

    private void TrainingStep()
    {
        // 0. DEBUG LOG
        if (episodeCount > 0 && episodeCount % episodesIntervalForDebug == 0 && stepCount == 0)
        {
            Debug.Log($"📊 Episodio {episodeCount} iniziato. QTable salvata.");
            SaveQTable();
        }

        // 1. LEGGI LO STATO ATTUALE (Coordinate XYZ della sferetta discretizzate)
        string currentState = GetCurrentState();
        EnsureStateExists(currentState);

        // 2. CALCOLA IL REWARD
        // Reward Base: Più la pinza REALE è vicina al cubo, meglio è
        float distToCube = Vector3.Distance(endEffector.position, targetCube.position);
        float reward = -distToCube;

        // IL TRUCCO PER L'IK: Penalizziamo l'IA se manda la sferetta rossa fuori portata!
        float ikError = Vector3.Distance(endEffector.position, ikTarget.position);
        if (ikError > 0.05f) // Se la pinza non riesce a stare dietro alla sferetta (è lontana più di 5cm)
        {
            reward -= 5f; // Penalità: "Non fare mosse che il robot fisico non può seguire!"
        }

        bool isSuccess = distToCube < 0.10f; // Successo se la pinza arriva a 10 cm dal cubo
        if (isSuccess)
        {
            reward = 100f; // Terminal Reward
            Debug.Log("🎯 BERSAGLIO RAGGIUNTO! Reward: +100");
        }

        // 3. AGGIORNA LA Q-TABLE (Equazione di Bellman)
        if (lastState != null && lastAction != -1)
        {
            float oldQ = qTable[lastState][lastAction];
            float maxFutureQ = qTable[currentState].Max();

            float newQ = oldQ + alpha * (reward + gamma * maxFutureQ - oldQ);
            qTable[lastState][lastAction] = newQ;
        }

        // Se ha vinto, resetta
        if (isSuccess)
        {
            episodeCount++;
            ResetEpisode();
            return;
        }

        // 4. SCEGLI LA PROSSIMA AZIONE (Epsilon-Greedy tra 6 direzioni)
        int action = ChooseAction(currentState);

        // 5. ESEGUI L'AZIONE SULLA SFERETTA ROSSA
        ApplyAction(action);

        // 6. SALVA IN MEMORIA
        lastState = currentState;
        lastAction = action;

        // 7. GESTIONE EPISODI
        stepCount++;
        if (stepCount >= maxStepsPerEpisode)
        {
            episodeCount++;
            ResetEpisode();
        }
    }

    private string GetCurrentState()
    {
        // 1. Calcoliamo la distanza vettoriale tra la sferetta e il cubo
        Vector3 offset = ikTarget.position - targetCube.position;

        // 2. Discretizziamo questa differenza (quanti "passi" ci separano)
        int x = Mathf.RoundToInt(offset.x / moveStep);
        int y = Mathf.RoundToInt(offset.y / moveStep);
        int z = Mathf.RoundToInt(offset.z / moveStep);

        // Lo stato ora significa: "Mi trovo a X,Y,Z passi di distanza dal bersaglio"
        return $"{x}_{y}_{z}";
    }

    private void EnsureStateExists(string state)
    {
        // Ora le azioni sono 6! (X+, X-, Y+, Y-, Z+, Z-)
        if (!qTable.ContainsKey(state))
        {
            qTable[state] = new float[6] { 0f, 0f, 0f, 0f, 0f, 0f };
        }
    }

    private int ChooseAction(string state)
    {
        if (Random.value < epsilon)
        {
            return Random.Range(0, 6);
        }

        float[] values = qTable[state];
        float maxValue = values.Max();
        return System.Array.IndexOf(values, maxValue);
    }

    private void ApplyAction(int action)
    {
        Vector3 pos = ikTarget.localPosition;

        if (action == 0) pos.x += moveStep;
        if (action == 1) pos.x -= moveStep;
        if (action == 2) pos.y += moveStep;
        if (action == 3) pos.y -= moveStep;
        if (action == 4) pos.z += moveStep;
        if (action == 5) pos.z -= moveStep;

        // Applichiamo la gabbia virtuale per non far scappare la sferetta
        pos.x = Mathf.Clamp(pos.x, minBounds.x, maxBounds.x);
        pos.y = Mathf.Clamp(pos.y, minBounds.y, maxBounds.y);
        pos.z = Mathf.Clamp(pos.z, minBounds.z, maxBounds.z);

        ikTarget.localPosition = pos;
    }

    private void ResetEpisode()
    {
        lastState = null;
        lastAction = -1;
        stepCount = 0;

        // Riporta la sferetta rossa in una posizione comoda e sicura iniziale
        ikTarget.localPosition = new Vector3(0f, 0.747f, -0.098f);

        // Genera il cubo bersaglio in un posto casuale nel range visibile
        targetCube.position = new Vector3(
            Random.Range(-0.2f, 0.2f),
            0.627f, // Attenzione a non metterlo sotto terra
            Random.Range(0.2f, 0.4f)
        );
    }

    private void SaveQTable()
    {
        using (StreamWriter writer = new StreamWriter(savePath))
        {
            writer.WriteLine("State,X+,X-,Y+,Y-,Z+,Z-");

            foreach (var kvp in qTable)
            {
                string line = $"{kvp.Key}," +
                              $"{kvp.Value[0].ToString(CultureInfo.InvariantCulture)}," +
                              $"{kvp.Value[1].ToString(CultureInfo.InvariantCulture)}," +
                              $"{kvp.Value[2].ToString(CultureInfo.InvariantCulture)}," +
                              $"{kvp.Value[3].ToString(CultureInfo.InvariantCulture)}," +
                              $"{kvp.Value[4].ToString(CultureInfo.InvariantCulture)}," +
                              $"{kvp.Value[5].ToString(CultureInfo.InvariantCulture)}";
                writer.WriteLine(line);
            }
        }
    }

    private void LoadQTable()
    {
        if (File.Exists(savePath))
        {
            using (StreamReader reader = new StreamReader(savePath))
            {
                reader.ReadLine();
                string line;
                while ((line = reader.ReadLine()) != null)
                {
                    string[] parts = line.Split(',');

                    if (parts.Length == 7) // 1 stringa stato + 6 float
                    {
                        string state = parts[0];
                        float[] qValues = new float[6] {
                            float.Parse(parts[1], CultureInfo.InvariantCulture),
                            float.Parse(parts[2], CultureInfo.InvariantCulture),
                            float.Parse(parts[3], CultureInfo.InvariantCulture),
                            float.Parse(parts[4], CultureInfo.InvariantCulture),
                            float.Parse(parts[5], CultureInfo.InvariantCulture),
                            float.Parse(parts[6], CultureInfo.InvariantCulture)
                        };
                        qTable[state] = qValues;
                    }
                }
            }
            Debug.Log($"<color=cyan>📂 Q-Table Caricata! Stati: {qTable.Count}</color>");
        }
    }
}