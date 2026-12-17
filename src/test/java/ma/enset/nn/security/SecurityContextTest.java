package ma.enset.nn.security;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SecurityContextTest {

    @AfterEach
    void tearDown() {
        SecurityContext.logout();
    }

    @Test
    void loginShouldRegisterUserAndRolesForCurrentThread() {
        assertFalse(SecurityContext.isAuthenticated());
        assertNull(SecurityContext.currentUsername());
        assertTrue(SecurityContext.currentRoles().isEmpty());
        assertFalse(SecurityContext.hasRole("USER"));

        SecurityContext.login("alice", "USER", "ADMIN");

        assertTrue(SecurityContext.isAuthenticated());
        assertEquals("alice", SecurityContext.currentUsername());
        assertTrue(SecurityContext.hasRole("USER"));
        assertTrue(SecurityContext.hasRole("ADMIN"));
        assertFalse(SecurityContext.hasRole("ROOT"));
        assertEquals(2, SecurityContext.currentRoles().size());
    }

    @Test
    void logoutShouldClearAuthentication() {
        SecurityContext.login("bob", "USER");
        SecurityContext.logout();

        assertFalse(SecurityContext.isAuthenticated());
        assertNull(SecurityContext.currentUsername());
        assertTrue(SecurityContext.currentRoles().isEmpty());
    }

    @Test
    void loginShouldRejectBlankUsernameAndIgnoreBlankRoles() {
        assertThrows(IllegalArgumentException.class, () -> SecurityContext.login(null, "USER"));
        assertThrows(IllegalArgumentException.class, () -> SecurityContext.login("   ", "USER"));

        SecurityContext.login("charlie", "USER", " ", null);
        assertEquals(1, SecurityContext.currentRoles().size());
        assertTrue(SecurityContext.hasRole("USER"));
    }
}
