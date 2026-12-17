package ma.enset.nn;

import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.TrainingSample;
import ma.enset.nn.observer.DashboardObserver;
import ma.enset.nn.security.SecurityContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.springframework.aop.support.AopUtils;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SpringBootTest(classes = NeuralNetworkApplication.class)
class NeuralNetworkApplicationTest {

    @Autowired
    private NeuralNetwork network;

    @Autowired
    private DashboardObserver dashboard;

    @AfterEach
    void tearDown() {
        SecurityContext.logout();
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
    void springContextShouldWireProxiedSecuredObservedAndTrainableNetwork() {
        assertTrue(AopUtils.isAopProxy(network), "Le bean NeuralNetwork doit être proxyfié par Spring AOP");
        assertEquals("Reseau-3-5-2", network.getName());
        assertEquals("Construction", network.getStateName());

        network.addObserver(dashboard);

        // Sécurité : l'aspect bloque l'appel sans authentification.
        assertThrows(SecurityException.class, () -> network.predict(new double[]{0, 0, 1}));

        SecurityContext.login("etudiant", "USER", "ADMIN");
        try {
            // État : predict est interdit en Construction et en Training.
            assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0, 0, 1}));

            network.fit();
            assertEquals("Training", network.getStateName());
            assertThrows(IllegalStateException.class, () -> network.predict(new double[]{0, 0, 1}));

            List<TrainingSample> dataset = List.of(
                    new TrainingSample(new double[]{0, 0, 1}, new double[]{1, 0}),
                    new TrainingSample(new double[]{0, 1, 1}, new double[]{1, 0}),
                    new TrainingSample(new double[]{1, 0, 1}, new double[]{0, 1}),
                    new TrainingSample(new double[]{1, 1, 1}, new double[]{0, 1})
            );
            network.train(dataset, 2000, 0.5);

            assertEquals("Trained", network.getStateName());
            assertTrue(network.getLastLoss() < 0.01, "La perte doit être inférieure à 0,01");
            for (TrainingSample sample : dataset) {
                double[] output = network.predict(sample.input());
                assertEquals(argmax(sample.target()), argmax(output));
            }

            // Observation : le tableau de bord a reçu les deux transitions d'état.
            List<String> events = dashboard.getEvents();
            assertTrue(events.stream().anyMatch(event -> event.contains("Construction -> Training")));
            assertTrue(events.stream().anyMatch(event -> event.contains("Training -> Trained")));
        } finally {
            SecurityContext.logout();
        }
    }
}
