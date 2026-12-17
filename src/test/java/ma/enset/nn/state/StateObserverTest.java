package ma.enset.nn.state;

import ma.enset.nn.activation.IdentityActivation;
import ma.enset.nn.activation.SigmoidActivation;
import ma.enset.nn.activation.SoftmaxActivation;
import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.NeuralNetworkBuilder;
import ma.enset.nn.core.TrainingSample;
import ma.enset.nn.observer.DashboardObserver;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StateObserverTest {

    private NeuralNetwork buildOrNetwork() {
        return new NeuralNetworkBuilder()
                .name("Reseau-OR")
                .seed(7L)
                .inputLayer("Entree", 2, new IdentityActivation())
                .hiddenLayer("Cachee", 2, new SigmoidActivation())
                .outputLayer("Sortie", 2, new SoftmaxActivation())
                .build();
    }

    private List<TrainingSample> orDataset() {
        return List.of(
                new TrainingSample(new double[]{0, 0}, new double[]{1, 0}),
                new TrainingSample(new double[]{0, 1}, new double[]{0, 1}),
                new TrainingSample(new double[]{1, 0}, new double[]{0, 1}),
                new TrainingSample(new double[]{1, 1}, new double[]{0, 1})
        );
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

    @Test
    void predictShouldBeForbiddenInConstructionAndTrainingStates() {
        NeuralNetwork network = buildOrNetwork();

        assertEquals("Construction", network.getStateName());
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0, 0}));

        network.fit();
        assertEquals("Training", network.getStateName());
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0, 0}));
    }

    @Test
    void trainFromConstructionShouldFitTrainAndReachTrainedState() {
        NeuralNetwork network = buildOrNetwork();
        List<TrainingSample> dataset = orDataset();

        network.train(dataset, 2000, 0.3);

        assertEquals("Trained", network.getStateName());
        assertEquals(2000, network.getEpochsTrained());
        assertTrue(network.getLastLoss() < 0.05, "La perte finale doit être faible");
        for (TrainingSample sample : dataset) {
            double[] output = network.predict(sample.input());
            assertEquals(argmax(sample.target()), argmax(output));
            assertEquals(1.0, output[0] + output[1], 1e-9);
        }
    }

    @Test
    void trainedStateShouldAllowPredictAndRejectDirectTrain() {
        NeuralNetwork network = buildOrNetwork();
        List<TrainingSample> dataset = orDataset();
        network.fit();
        network.train(dataset, 2000, 0.3);

        assertTrue(network.getLayer(1).neurons().size() == 2);
        double[] prediction = network.predict(new double[]{0, 1});
        assertEquals(1, argmax(prediction));

        assertThrows(IllegalStateException.class, () -> network.train(dataset, 10, 0.1));

        // fit() depuis Trained relance un nouvel entraînement : Trained -> Training.
        network.fit();
        assertEquals("Training", network.getStateName());
        assertThrows(IllegalStateException.class, () -> network.predict(new double[]{1, 1}));

        network.train(dataset, 2000, 0.3);
        assertEquals("Trained", network.getStateName());
        assertEquals(1, argmax(network.predict(new double[]{1, 1})));
    }

    @Test
    void observerShouldReceiveOnlyStateTransitions() {
        NeuralNetwork network = buildOrNetwork();
        DashboardObserver dashboard = new DashboardObserver();
        network.addObserver(dashboard);
        network.addObserver(null);
        network.addObserver(dashboard);

        network.fit();
        network.train(orDataset(), 2000, 0.3);

        List<String> events = dashboard.getEvents();
        assertEquals(2, events.size());
        assertTrue(events.get(0).contains("Construction -> Training"));
        assertTrue(events.get(0).contains("couches=3"));
        assertTrue(events.get(0).contains("connexions=8"));
        assertTrue(events.get(1).contains("Training -> Trained"));
        assertTrue(events.get(1).contains("epochs=2000"));
    }

    @Test
    void removedObserverShouldNoLongerBeNotified() {
        NeuralNetwork network = buildOrNetwork();
        DashboardObserver dashboard = new DashboardObserver();
        network.addObserver(dashboard);
        network.fit();
        assertEquals(1, dashboard.getEvents().size());

        network.removeObserver(dashboard);
        network.removeObserver(null);
        network.train(orDataset(), 2000, 0.3);

        assertEquals(1, dashboard.getEvents().size());
        assertFalse(dashboard.getEvents().stream().anyMatch(event -> event.contains("Training -> Trained")));
    }
}
