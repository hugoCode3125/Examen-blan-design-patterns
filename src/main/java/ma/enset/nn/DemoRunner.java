package ma.enset.nn;

import ma.enset.nn.adapter.LegacyActivationAdapter;
import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;
import ma.enset.nn.decorator.LoggingLayerDecorator;
import ma.enset.nn.decorator.StatisticsLayerDecorator;
import ma.enset.nn.legacy.LegacyTanhActivation;
import ma.enset.nn.observer.DashboardObserver;
import ma.enset.nn.security.SecurityContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Scénario de démonstration : états du réseau, observateur, entraînement supervisé,
 * décorateurs de couches, adaptateur de fonction legacy et sécurité par aspect.
 */
@Component
public class DemoRunner {

    private static final Logger log = LoggerFactory.getLogger(DemoRunner.class);

    private final NeuralNetwork network;
    private final DashboardObserver dashboard;

    public DemoRunner(NeuralNetwork network, DashboardObserver dashboard) {
        this.network = network;
        this.dashboard = dashboard;
    }

    public void runDemo() {
        Locale.setDefault(Locale.US);
        network.addObserver(dashboard);

        log.info("========== Démonstration du réseau de neurones ==========");
        log.info("Réseau '{}' : {} couches, {} connexions, état initial = {}",
                network.getName(), network.getLayers().size(),
                network.getConnectionCount(), network.getStateName());

        // 1. Sécurité : sans authentification, l'appel est refusé par l'aspect.
        try {
            network.predict(new double[]{0, 0, 1});
        } catch (RuntimeException exception) {
            log.info("Accès non authentifié refusé : {}", exception.getMessage());
        }

        SecurityContext.login("etudiant", "USER", "ADMIN");
        try {
            // 2. En état Construction, predict est interdit.
            try {
                network.predict(new double[]{0, 0, 1});
            } catch (RuntimeException exception) {
                log.info("Prédiction en état {} refusée : {}", network.getStateName(), exception.getMessage());
            }

            // 3. fit() initialise les connexions et passe en état Training.
            network.fit();
            log.info("Après fit() : état = {}, {} connexions initialisées", network.getStateName(), network.getConnectionCount());

            try {
                network.predict(new double[]{0, 0, 1});
            } catch (RuntimeException exception) {
                log.info("Prédiction en état {} refusée : {}", network.getStateName(), exception.getMessage());
            }

            // 4. train() entraîne le réseau puis le fait passer en état Trained.
            // Problème linéairement séparable : classe 1 si x1 vaut 1, sinon classe 0.
            List<TrainingSample> dataset = List.of(
                    new TrainingSample(new double[]{0, 0, 1}, new double[]{1, 0}),
                    new TrainingSample(new double[]{0, 1, 1}, new double[]{1, 0}),
                    new TrainingSample(new double[]{1, 0, 1}, new double[]{0, 1}),
                    new TrainingSample(new double[]{1, 1, 1}, new double[]{0, 1})
            );
            network.train(dataset, 2000, 0.5);
            log.info("Après train() : état = {}, epochs = {}, loss = {}",
                    network.getStateName(), network.getEpochsTrained(), String.format("%.6f", network.getLastLoss()));

            // 5. predict() est maintenant autorisé.
            log.info("--- Prédictions après entraînement ---");
            for (TrainingSample sample : dataset) {
                double[] output = network.predict(sample.input());
                log.info("entrée={} -> sortie={} -> classe prédite={} (classe attendue={})",
                        Arrays.toString(sample.input()),
                        formatVector(output),
                        argmax(output),
                        argmax(sample.target()));
            }

            // 6. Décorateurs : ajout dynamique de statistiques et de journalisation à la couche cachée.
            StatisticsLayerDecorator[] statistics = new StatisticsLayerDecorator[1];
            network.decorateLayer(1, layer -> {
                statistics[0] = new StatisticsLayerDecorator(layer);
                return new LoggingLayerDecorator(statistics[0]);
            });
            double[] decoratedOutput = network.predict(new double[]{1, 0, 1});
            log.info("Couche cachée décorée : sortie={}, min={}, max={}, moyenne={}",
                    formatVector(decoratedOutput),
                    String.format("%.6f", statistics[0].getLastMin()),
                    String.format("%.6f", statistics[0].getLastMax()),
                    String.format("%.6f", statistics[0].getLastAverage()));

            // 7. Adapter : réutilisation de l'ancienne fonction d'activation tanh.
            ActivationFunction adapted = new LegacyActivationAdapter(new LegacyTanhActivation());
            log.info("--- Adapter LegacyTanh ---");
            for (double value : new double[]{-1.0, 0.0, 1.0}) {
                log.info("LegacyTanh({}) = {} (dérivée en sortie = {})",
                        value,
                        String.format("%.6f", adapted.apply(value)),
                        String.format("%.6f", adapted.derivative(adapted.apply(value))));
            }

            // 8. Journal des notifications de l'observateur.
            log.info("--- Événements du tableau de bord ---");
            for (String event : dashboard.getEvents()) {
                log.info(event);
            }
        } finally {
            SecurityContext.logout();
        }
    }

    private String formatVector(double[] values) {
        StringBuilder builder = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                builder.append(", ");
            }
            builder.append(String.format("%.6f", values[i]));
        }
        return builder.append(']').toString();
    }

    private int argmax(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
