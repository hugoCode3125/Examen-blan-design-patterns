package ma.enset.nn.observer;

import ma.enset.nn.core.NeuralNetwork;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Observateur concret : tableau de bord qui enregistre et affiche l'état du réseau.
 */
@Component
public class DashboardObserver implements NetworkObserver {

    private static final Logger log = LoggerFactory.getLogger(DashboardObserver.class);

    private final List<String> events = new ArrayList<>();

    @Override
    public void onStateChanged(NeuralNetwork network, String previousState, String newState) {
        String event = String.format(
                "Dashboard [%s] : %s -> %s | couches=%d | connexions=%d | epochs=%d",
                network.getName(),
                previousState,
                newState,
                network.getLayers().size(),
                network.getConnectionCount(),
                network.getEpochsTrained());
        events.add(event);
        log.info(event);
    }

    public List<String> getEvents() {
        return Collections.unmodifiableList(events);
    }
}
